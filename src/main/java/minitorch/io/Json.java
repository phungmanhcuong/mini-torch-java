package minitorch.io;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * A small reader for JSON text, enough for the header of a weight file. It gives back plain Java values: a Map for
 * {...} (in the order written), a List for [...], a String, a Boolean, null, and for a number: a Long when it is
 * written as a whole number (12, -3), a Double when it has a point or an exponent (12.0, 1e3) or is too big for a
 * Long.
 */
public final class Json {
    /** How deep {...} and [...] may sit inside each other: deeper text is refused, so it cannot use up the stack. */
    private static final int MAX_DEPTH = 64;
    private static final Pattern NUMBER = Pattern.compile("-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?");
    private static final Pattern HEX4 = Pattern.compile("[0-9a-fA-F]{4}");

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
                for (int i = 0; i < out.length(); i++) {  // \ud83d must be followed by its other half: proper text, which safetensors asks for
                    boolean high = Character.isHighSurrogate(out.charAt(i));
                    if (high && i + 1 < out.length() && Character.isLowSurrogate(out.charAt(i + 1))) {
                        i++;
                    } else if (high || Character.isLowSurrogate(out.charAt(i))) {
                        throw wrong("half of a character pair in a string");
                    }
                }
                return out.toString();
            }
            if (c < 0x20) {
                throw wrong("a line break or control character inside a string");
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
                    if (at + 4 > text.length() || !HEX4.matcher(text.substring(at, at + 4)).matches()) {
                        throw wrong("\\u needs four hex digits");
                    }
                    out.append((char) Integer.parseInt(text.substring(at, at + 4), 16));
                    at += 4;
                }
                default -> throw wrong("an unknown mark after a backslash: " + mark);
            }
        }
    }

    /** A number exactly as JSON writes it: -12, 0.5, 1e-3; not +1, .5, 1. or 01, and not too big for a double. */
    private Number number() {
        Matcher number = NUMBER.matcher(text).region(at, text.length());
        if (!number.lookingAt()) {
            throw wrong("a value was expected");
        }
        double value = Double.parseDouble(number.group());
        if (Double.isInfinite(value)) {
            throw wrong("a number too big to hold");
        }
        at = number.end();
        if (number.group(2) == null && number.group(3) == null && !number.group().equals("-0")) {
            // no point, no exponent: a whole number (-0 is not one: it is the decimal number "minus zero")
            try {
                return Long.valueOf(number.group());
            } catch (NumberFormatException tooBig) {
                return value;
            }
        }
        return value;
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
