package minitorch.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.Shape;
import minitorch.Tensor;
import minitorch.Torch;

import org.junit.jupiter.api.Test;

/**
 * The lists and dictionaries of parts, and the ways to walk through a model. What PyTorch 2.15 prints for the same
 * model is written next to each check.
 */
class ContainersTest {
    /** A model with a list, a dictionary, a list of weights and a buffer, as a PyTorch user would write it. */
    private static final class Net extends Module {
        final ModuleList blocks = registerModule("blocks", new ModuleList(new Linear(2, 2), new Linear(2, 2)));
        final ModuleDict heads = registerModule("heads", new ModuleDict());
        final ParameterList scales = registerModule("scales", new ParameterList(new Parameter(Torch.ones(2))));
        final BatchNorm2d norm = registerModule("norm", new BatchNorm2d(2));

        Net() {
            heads.put("left", new Linear(2, 1)).put("right", new Identity());
            scales.append(new Parameter(Torch.zeros(1)));
        }

        @Override
        public Tensor forward(Tensor x) {
            Tensor out = x;
            for (Module block : blocks) {
                out = block.forward(out);
            }
            return heads.get("left").forward(out.mul(scales.get(0))).add(scales.get(-1));
        }
    }

    private static <T> List<String> names(List<Map.Entry<String, T>> entries) {
        List<String> names = new ArrayList<>();
        entries.forEach(entry -> names.add(entry.getKey()));
        return names;
    }

    @Test
    void theNamesAreTheOnesPyTorchGives() {
        Net net = new Net();
        // PyTorch: [n for n, _ in net.named_parameters()]
        assertEquals(List.of("blocks.0.weight", "blocks.0.bias", "blocks.1.weight", "blocks.1.bias",
                             "heads.left.weight", "heads.left.bias", "scales.0", "scales.1", "norm.weight",
                             "norm.bias"), names(net.namedParameters()));
        // PyTorch: [n for n, _ in net.named_modules()]
        assertEquals(List.of("", "blocks", "blocks.0", "blocks.1", "heads", "heads.left", "heads.right", "scales",
                             "norm"), names(net.namedModules()));
        assertSame(net, net.namedModules().get(0).getValue());
        // PyTorch: [n for n, _ in net.named_buffers()]
        assertEquals(List.of("norm.running_mean", "norm.running_var", "norm.num_batches_tracked"),
                     names(net.namedBuffers()));
        assertEquals(3, net.buffers().size());
        assertEquals(List.of(net.blocks, net.heads, net.scales, net.norm), net.children());
        assertEquals(Shape.of(1, 1), net.forward(Torch.ones(1, 2)).shape(), "the model runs");
    }

    @Test
    void aPartOrABufferReachedTwiceIsListedOnce() {
        Linear shared = new Linear(2, 2);
        BatchNorm2d norm = new BatchNorm2d(2);
        Sequential model = new Sequential(shared, norm, shared, norm);
        assertEquals(List.of("", "0", "1"), names(model.namedModules()));
        assertEquals(3, model.buffers().size());
    }

    @Test
    void aModuleListCountsFromTheEndAndCanGrow() {
        Linear first = new Linear(1, 1);
        Tanh last = new Tanh();
        ModuleList list = new ModuleList(List.of(first));
        assertSame(list, list.append(last));
        assertEquals(2, list.size());
        assertSame(first, list.get(0));
        assertSame(last, list.get(-1));
        List<Module> walked = new ArrayList<>();
        list.forEach(walked::add);
        assertEquals(List.of(first, last), walked);
        assertThrows(IndexOutOfBoundsException.class, () -> list.get(2));
        Tensor x = Torch.ones(1);
        assertThrows(UnsupportedOperationException.class, () -> list.forward(x));
    }

    @Test
    void aModuleDictKeepsTheOrderAndReplacesByName() {
        Map<String, Module> start = new LinkedHashMap<>();
        start.put("b", new Tanh());
        start.put("a", new ReLU());
        ModuleDict dict = new ModuleDict(start);
        assertEquals(List.of("b", "a"), dict.keys());
        Sigmoid other = new Sigmoid();
        dict.put("b", other);
        assertEquals(List.of("b", "a"), dict.keys(), "replacing keeps the place, as in PyTorch");
        assertSame(other, dict.get("b"));
        assertEquals(List.of(other, start.get("a")), dict.children());
        assertEquals(2, dict.size());
        assertTrue(dict.containsKey("a"));
        assertFalse(dict.containsKey("c"));
        assertNull(dict.get("c"));
        Tanh dotted = new Tanh();
        assertThrows(IllegalArgumentException.class, () -> dict.put("a.b", dotted), "PyTorch refuses a dot too");
        Tensor x = Torch.ones(1);
        assertThrows(UnsupportedOperationException.class, () -> dict.forward(x));
    }

    @Test
    void aParameterListNamesItsWeightsByPlace() {
        Parameter one = new Parameter(Torch.ones(2));
        Parameter two = new Parameter(Torch.zeros(3));
        ParameterList list = new ParameterList(one).append(two);
        assertEquals(List.of("0", "1"), new ArrayList<>(list.stateDict().keySet()));
        assertEquals(2, list.size());
        assertSame(two, list.get(-1));
        List<Parameter> walked = new ArrayList<>();
        list.forEach(walked::add);
        assertEquals(List.of(one, two), walked);
        Tensor x = Torch.ones(1);
        assertThrows(UnsupportedOperationException.class, () -> list.forward(x));
    }

    @Test
    void applyVisitsTheInnermostPartsFirstAndThePartItselfLast() {
        Net net = new Net();
        List<Module> visited = new ArrayList<>();
        assertSame(net, net.apply(visited::add));
        // PyTorch: net.apply(lambda m: print(type(m).__name__))
        // Linear Linear ModuleList Linear Identity ModuleDict ParameterList BatchNorm2d Net
        assertEquals(List.of(net.blocks.get(0), net.blocks.get(1), net.blocks, net.heads.get("left"),
                             net.heads.get("right"), net.heads, net.scales, net.norm, net), visited);
        net.apply(part -> {
            if (part instanceof Linear linear) {
                Init.constant(linear.weight(), 0.5);
            }
        });
        assertEquals(0.5f, ((Linear) net.blocks.get(1)).weight().data()[3]);
    }

    @Test
    void aFrozenPartCollectsNoGradient() {
        Net net = new Net();
        assertSame(net.blocks, net.blocks.requiresGrad(false));
        net.forward(Torch.ones(3, 2)).sum().backward();
        assertNull(((Linear) net.blocks.get(0)).weight().grad(), "frozen: no gradient");
        assertTrue(((Linear) net.heads.get("left")).weight().grad() != null, "the rest still trains");
        net.zeroGrad();
        net.requiresGrad(true);
        net.forward(Torch.ones(3, 2)).sum().backward();
        assertTrue(((Linear) net.blocks.get(0)).weight().grad() != null, "switched on again");
    }

    @Test
    void aSequentialCanGrowAndIdentityChangesNothing() {
        Sequential model = new Sequential(new Identity());
        assertSame(model, model.append(new Identity()));
        assertEquals(2, model.size());
        Tensor x = Torch.tensor(1f, -2f);
        assertSame(x, model.forward(x));
    }

    @Test
    void aBufferThatIsNotPersistentIsListedButNotSaved() {
        class Cached extends Module {
            final Tensor kept = registerBuffer("kept", Torch.zeros(2));
            final Tensor cache = registerBuffer("cache", Torch.ones(3), false);

            @Override
            public Tensor forward(Tensor x) {
                return x;
            }
        }
        Cached part = new Cached();
        assertEquals(List.of("kept", "cache"), part.namedBuffers().stream().map(Map.Entry::getKey).toList());
        assertEquals(List.of("kept"), List.copyOf(part.stateDict().keySet()));
        part.loadStateDict(Map.of("kept", Torch.ones(2)));
        assertEquals(1f, part.kept.data()[0]);
        assertEquals(1f, part.cache.data()[0]);
    }
}
