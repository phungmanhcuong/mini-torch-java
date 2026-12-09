package minitorch.examples;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import minitorch.Tensor;
import minitorch.Torch;
import minitorch.io.Json;
import minitorch.nn.Embedding;
import minitorch.nn.Functional;
import minitorch.nn.Linear;
import minitorch.nn.Module;
import minitorch.nn.RMSNorm;
import minitorch.nn.Sequential;

/**
 * Example 4: a real language model, SmolLM2-135M (a small Llama: 135 million weights, 30 layers), built from this
 * library's own operations. It reads the weight files that Hugging Face and small-llm-json-cpu write, gives the
 * same scores as they do, and can be trained further.
 *
 * <p>How the model computes, top to bottom:
 * <ol>
 *   <li>Each token number becomes a row of 576 numbers ({@link Embedding}).</li>
 *   <li>30 layers change those numbers. A layer is attention (each token looks at itself and the tokens before it)
 *       and then a feed-forward part (each token alone); each adds its result to the running numbers.</li>
 *   <li>A last norm, then the output layer gives a score to every token that could come next. The output layer has
 *       no weights of its own: it reuses the embedding table ("tied weights").</li>
 * </ol>
 *
 * Everything is written for clarity, not speed: attention is three matrix products and a softmax, the positions are
 * a multiplication by constants. small-llm-json-cpu has hand-fused versions of the same steps and is faster.
 */
public final class SmolLm {
    /** A label that is not scored: the prompt and the padding (PyTorch's ignore_index). */
    public static final int NOT_SCORED = -100;

    private SmolLm() {
    }

    /** The model's sizes, as in a Hugging Face config.json. */
    public record Config(int vocabSize, int hiddenSize, int intermediateSize, int layers, int heads, int kvHeads,
                         int headDim, double rmsNormEps, double ropeTheta) {
        public Config {
            if (heads % kvHeads != 0 || headDim % 2 != 0) {
                throw new IllegalArgumentException("the heads must be a multiple of the key/value heads, and a head "
                                                   + "needs an even number of numbers");
            }
        }

        /** SmolLM2-135M. */
        public static Config smolLm2() {
            return new Config(49152, 576, 1536, 30, 9, 3, 64, 1e-5, 100000.0);
        }

        /** From a config.json that names every size (as SmolLM2's does). */
        public static Config read(Path file) {
            Map<?, ?> values;
            try {
                values = (Map<?, ?>) Json.parse(Files.readString(file));
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            int hidden = whole(values, "hidden_size");
            int heads = whole(values, "num_attention_heads");
            return new Config(whole(values, "vocab_size"), hidden, whole(values, "intermediate_size"),
                              whole(values, "num_hidden_layers"), heads, whole(values, "num_key_value_heads"),
                              values.get("head_dim") == null ? hidden / heads : whole(values, "head_dim"),
                              ((Number) values.get("rms_norm_eps")).doubleValue(),
                              ((Number) values.get("rope_theta")).doubleValue());
        }

        private static int whole(Map<?, ?> values, String name) {
            if (!(values.get(name) instanceof Long number)) {
                throw new IllegalArgumentException("config.json: " + name + " must be a whole number");
            }
            return Math.toIntExact(number);
        }
    }

    /**
     * What attention needs to know about where the tokens stand, for rows of one length: the rotary angles and the
     * "no looking ahead" mask. Every layer uses the same ones, so the model makes them once per call.
     */
    static final class Positions {
        private final Config config;
        private Tensor cos;
        private Tensor sin;
        private Tensor mask;

        Positions(Config config) {
            this.config = config;
        }

        /** Makes the angles and the mask for rows of {@code length} tokens standing at 0, 1, 2, ... */
        void prepare(int length) {
            if (mask != null && mask.size(0) == length) {
                return;
            }
            int d = config.headDim();
            float[] cosines = new float[length * d];
            float[] sines = new float[length * d];
            for (int i = 0; i < d / 2; i++) {
                // Pair i turns by theta^(-2i/d) for every step along the text; 32-bit numbers, as the trained model saw.
                float speed = 1f / (float) Math.pow((float) config.ropeTheta(), (float) (2 * i) / d);
                for (int t = 0; t < length; t++) {
                    float angle = t * speed;
                    cosines[t * d + i] = cosines[t * d + i + d / 2] = (float) Math.cos(angle);
                    sines[t * d + i] = sines[t * d + i + d / 2] = (float) Math.sin(angle);
                }
            }
            cos = new Tensor(cosines, 1, 1, length, d);  // the same for every row and every head
            sin = new Tensor(sines, 1, 1, length, d);
            float[] allowed = new float[length * length];
            for (int query = 0; query < length; query++) {
                for (int key = query + 1; key < length; key++) {
                    allowed[query * length + key] = Float.NEGATIVE_INFINITY;  // a later token: its score becomes 0
                }
            }
            mask = new Tensor(allowed, length, length);
        }

        /**
         * Rotary positions: the numbers of a head are taken in pairs (number i with number i + half), and each pair
         * (a, b) is turned by its angle: (a cos - b sin, b cos + a sin). The score between two tokens then depends
         * on how far apart they stand.
         */
        Tensor rotate(Tensor x) {
            int half = config.headDim() / 2;
            Tensor swapped = Torch.cat(List.of(x.slice(-1, half, 2 * half).neg(), x.slice(-1, 0, half)), -1);
            return x.mul(cos).add(swapped.mul(sin));
        }

        Tensor mask() {
            return mask;
        }
    }

    /** Attention: each token mixes in the values of the tokens before it, weighted by how well they match. */
    static final class Attention extends Module {
        private final Config config;
        private final Positions positions;
        private final Linear q;
        private final Linear k;
        private final Linear v;
        private final Linear o;
        private final int[] sharedBy;

        Attention(Config config, Positions positions) {
            this.config = config;
            this.positions = positions;
            int size = config.hiddenSize();
            q = registerModule("q_proj", new Linear(size, config.heads() * config.headDim(), false));
            k = registerModule("k_proj", new Linear(size, config.kvHeads() * config.headDim(), false));
            v = registerModule("v_proj", new Linear(size, config.kvHeads() * config.headDim(), false));
            o = registerModule("o_proj", new Linear(config.heads() * config.headDim(), size, false));
            // There are fewer key/value heads than query heads: key/value head 0 serves query heads 0, 1, 2, ...
            sharedBy = new int[config.heads()];
            for (int head = 0; head < sharedBy.length; head++) {
                sharedBy[head] = head / (config.heads() / config.kvHeads());
            }
        }

        @Override
        public Tensor forward(Tensor x) {  // (rows, length, hidden)
            int rows = x.size(0);
            int length = x.size(1);
            int d = config.headDim();
            // (rows, heads, length, d): every head has its own queries, keys and values
            Tensor queries = positions.rotate(q.forward(x).reshape(rows, length, config.heads(), d).transpose(1, 2));
            Tensor keys = positions.rotate(k.forward(x).reshape(rows, length, config.kvHeads(), d).transpose(1, 2))
                .indexSelect(1, sharedBy);
            Tensor values = v.forward(x).reshape(rows, length, config.kvHeads(), d).transpose(1, 2)
                .indexSelect(1, sharedBy);
            // how well each query matches each key; a token ahead gets minus infinity, so softmax gives it 0
            Tensor scores = queries.matmul(keys.transpose(2, 3)).mul(1.0 / Math.sqrt(d)).add(positions.mask());
            Tensor mixed = scores.softmax(-1).matmul(values);  // (rows, heads, length, d)
            return o.forward(mixed.transpose(1, 2).reshape(rows, length, config.heads() * d));
        }
    }

    /** The feed-forward part ("SwiGLU"): widen two ways, let one way gate the other, narrow again. */
    static final class FeedForward extends Module {
        private final Linear gate;
        private final Linear up;
        private final Linear down;

        FeedForward(Config config) {
            gate = registerModule("gate_proj", new Linear(config.hiddenSize(), config.intermediateSize(), false));
            up = registerModule("up_proj", new Linear(config.hiddenSize(), config.intermediateSize(), false));
            down = registerModule("down_proj", new Linear(config.intermediateSize(), config.hiddenSize(), false));
        }

        @Override
        public Tensor forward(Tensor x) {
            return down.forward(SwiGlu.apply(gate.forward(x), up.forward(x)));  // silu(gate) * up, one pass
        }
    }

    /** One layer: attention, then the feed-forward part; each adds its result to the running numbers. */
    static final class Block extends Module {
        private final RMSNorm inputNorm;
        private final Attention attention;
        private final RMSNorm afterAttentionNorm;
        private final FeedForward feedForward;

        Block(Config config, Positions positions) {
            inputNorm = registerModule("input_layernorm", new RMSNorm(config.hiddenSize(), config.rmsNormEps()));
            attention = registerModule("self_attn", new Attention(config, positions));
            afterAttentionNorm = registerModule("post_attention_layernorm",
                                                new RMSNorm(config.hiddenSize(), config.rmsNormEps()));
            feedForward = registerModule("mlp", new FeedForward(config));
        }

        @Override
        public Tensor forward(Tensor x) {
            Tensor seen = x.add(attention.forward(inputNorm.forward(x)));
            return seen.add(feedForward.forward(afterAttentionNorm.forward(seen)));
        }
    }

    /** The embedding table, the layers and the last norm, under the names Hugging Face gives them. */
    static final class Body extends Module {
        private final Embedding embedding;
        private final Sequential layers;
        private final RMSNorm norm;

        Body(Config config, Positions positions) {
            embedding = registerModule("embed_tokens", new Embedding(config.vocabSize(), config.hiddenSize()));
            Module[] blocks = new Module[config.layers()];
            for (int i = 0; i < blocks.length; i++) {
                blocks[i] = new Block(config, positions);
            }
            layers = registerModule("layers", new Sequential(blocks));
            norm = registerModule("norm", new RMSNorm(config.hiddenSize(), config.rmsNormEps()));
        }

        @Override
        public Tensor forward(Tensor embedded) {
            return norm.forward(layers.forward(embedded));
        }
    }

    /** The whole model. Its weights have Hugging Face's names: "model.layers.0.self_attn.q_proj.weight", ... */
    public static final class Net extends Module {
        private final Config config;
        private final Positions positions;
        private final Body body;

        public Net(Config config) {
            this.config = config;
            this.positions = new Positions(config);
            this.body = registerModule("model", new Body(config, positions));
        }

        public Config config() {
            return config;
        }

        /** The model's numbers for every token: ids, row after row, of shape (rows, length) to (rows, length, hidden). */
        public Tensor hidden(int[] ids, int rows, int length) {
            positions.prepare(length);
            return body.forward(body.embedding.forward(ids, rows, length));
        }

        /** A score for every token that could come next, from the model's numbers: the tied output layer. */
        public Tensor scores(Tensor hidden) {
            return Functional.linear(hidden, body.embedding.weight());
        }

        /** Token ids as a tensor of whole numbers, of shape (rows, length), to scores (rows, length, vocabulary). */
        @Override
        public Tensor forward(Tensor ids) {
            if (ids.dim() != 2) {
                throw new IllegalArgumentException("the ids must have the shape (rows, length); got " + ids.shape());
            }
            positions.prepare(ids.size(1));
            return scores(body.forward(body.embedding.forward(ids)));
        }

        /**
         * The training loss of a batch: the model's numbers at place t are its guess for token t + 1, and only the
         * places whose next token has a label count (the answer; not the prompt, not the padding). The output layer
         * runs only at those places, which saves a row of 49,152 scores for every other one.
         */
        public Tensor loss(int[] ids, int[] labels, int rows, int length) {
            List<Integer> places = new ArrayList<>();
            List<Integer> targets = new ArrayList<>();
            for (int row = 0; row < rows; row++) {
                for (int t = 0; t + 1 < length; t++) {
                    if (labels[row * length + t + 1] != NOT_SCORED) {
                        places.add(row * length + t);
                        targets.add(labels[row * length + t + 1]);
                    }
                }
            }
            Tensor scored = hidden(ids, rows, length).reshape(rows * length, config.hiddenSize())
                .indexSelect(0, places.stream().mapToInt(Integer::intValue).toArray());
            return Functional.crossEntropy(scores(scored), targets.stream().mapToInt(Integer::intValue).toArray());
        }

        /**
         * Greedy writing: take the token with the highest score, add it to the text, run again; stop after the end
         * token or {@code maxNewTokens}. Returns the new tokens. (The simple way: the whole text is read again for
         * every new token. Real systems keep a cache.)
         */
        public int[] write(int[] prompt, int maxNewTokens, int endId) {
            int[] text = prompt.clone();
            try (var off = Torch.noGrad()) {
                for (int step = 0; step < maxNewTokens; step++) {
                    Tensor last = hidden(text, 1, text.length).slice(1, text.length - 1, text.length);
                    int next = scores(last).argmax();
                    text = Arrays.copyOf(text, text.length + 1);
                    text[text.length - 1] = next;
                    if (next == endId) {
                        break;
                    }
                }
            }
            return Arrays.copyOfRange(text, prompt.length, text.length);
        }
    }
}
