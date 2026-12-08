package minitorch.io;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A small reader for JSON text, enough for the header of a weight file. It gives back plain Java values: a Map for
 * {...} (in the order written), a List for [...], a String, a Double for every number, a Boolean, or null.
 */
public final class Json {
    /** How deep {...} and [...] may sit inside each other: deeper text is refused, so it cannot use up the stack. */
    private static final int MAX_DEPTH = 64;

    private final String text;
    private int at;
    private int depth;

    private Json(String text) {
        this.text = text;
    }

    /** The value that the text holds. Text that is not JSON, or has anything after the value, is refused. */
    public static Object parse(String text) {
        Json reader = new Json(text);
        Object value = reader.value();
        reader.spaces();
        if (reader.at != text.length()) {
            throw reader.wrong("something after the end of the value");
        }
        return value;
    }

    /** A string as JSON text, in quotes, with the marks that JSON asks for. */
    public static String quote(String value) {
        StringBuilder out = new StringBuilder("\"");
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            if (c == '"' || c == '\\') {
                out.append('\\').append(c);
            } else if (c < 0x20) {
                out.append(String.format("\\u%04x", (int) c));
            } else {
                out.append(c);
            }
        }
        return out.append('"').toString();
    }

    private Object value() {
        spaces();
        if (at >= text.length()) {
            throw wrong("the text ends where a value should be");
        }
        char c = text.charAt(at);
        if (c == '{' || c == '[') {
            if (++depth > MAX_DEPTH) {
                throw wrong("more than " + MAX_DEPTH + " levels inside each other");
            }
            Object inside = c == '{' ? object() : array();
            depth--;
            return inside;
        }
        if (c == '"') {
            return string();
        }
        if (word("true")) {
            return Boolean.TRUE;
        }
        if (word("false")) {
            return Boolean.FALSE;
        }
        if (word("null")) {
            return null;
        }
        return number();
    }

    private Map<String, Object> object() {
        Map<String, Object> map = new LinkedHashMap<>();
        at++;  // {
        spaces();
        if (peek() == '}') {
            at++;
            return map;
        }
        while (true) {
            spaces();
            if (peek() != '"') {
                throw wrong("a name in quotes was expected");
            }
            String name = string();
            spaces();
            expect(':');
            map.put(name, value());
            spaces();
            if (peek() == ',') {
                at++;
            } else {
                expect('}');
                return map;
            }
        }
    }

    private List<Object> array() {
        List<Object> list = new ArrayList<>();
        at++;  // [
        spaces();
        if (peek() == ']') {
            at++;
            return list;
        }
        while (true) {
            list.add(value());
            spaces();
            if (peek() == ',') {
                at++;
            } else {
                expect(']');
                return list;
            }
        }
    }

    private String string() {
        StringBuilder out = new StringBuilder();
        at++;  // the opening quote
        while (true) {
            if (at >= text.length()) {
                throw wrong("a string without its closing quote");
            }
            char c = text.charAt(at++);
            if (c == '"') {
                return out.toString();
            }
            if (c != '\\') {
                out.append(c);
                continue;
            }
            if (at >= text.length()) {
                throw wrong("a string that ends after a backslash");
            }
            char mark = text.charAt(at++);
            switch (mark) {
                case '"', '\\', '/' -> out.append(mark);
                case 'b' -> out.append('\b');
                case 'f' -> out.append('\f');
                case 'n' -> out.append('\n');
                case 'r' -> out.append('\r');
                case 't' -> out.append('\t');
                case 'u' -> {
                    if (at + 4 > text.length()) {
                        throw wrong("\\u needs four more characters");
                    }
                    try {
                        out.append((char) Integer.parseInt(text.substring(at, at + 4), 16));
                    } catch (NumberFormatException e) {
                        throw wrong("\\u needs four hex digits");
                    }
                    at += 4;
                }
                default -> throw wrong("an unknown mark after a backslash: " + mark);
            }
        }
    }

    private Double number() {
        int start = at;
        while (at < text.length() && "+-0123456789.eE".indexOf(text.charAt(at)) >= 0) {
            at++;
        }
        try {
            return Double.valueOf(text.substring(start, at));
        } catch (NumberFormatException e) {
            at = start;
            throw wrong("a value was expected");
        }
    }

    private boolean word(String word) {
        if (text.startsWith(word, at)) {
            at += word.length();
            return true;
        }
        return false;
    }

    private void spaces() {
        while (at < text.length() && " \t\r\n".indexOf(text.charAt(at)) >= 0) {
            at++;
        }
    }

    private char peek() {
        return at < text.length() ? text.charAt(at) : '\0';
    }

    private void expect(char wanted) {
        if (peek() != wanted) {
            throw wrong("'" + wanted + "' was expected");
        }
        at++;
    }

    private IllegalArgumentException wrong(String what) {
        return new IllegalArgumentException("not JSON at character " + at + ": " + what);
    }
}
