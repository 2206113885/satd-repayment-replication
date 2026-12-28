import java.io.*;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.*;
import javax.tools.*;
import com.sun.source.tree.*;
import com.sun.source.util.*;
import com.sun.tools.javac.parser.ScannerFactory;
import com.sun.tools.javac.parser.Tokens;
import com.sun.tools.javac.util.Context;
import com.sun.tools.javac.util.Log;

/** Parse only: never resolve symbols, execute code, or change official extraction. */
public class SatdJavaFrontend {
    static final JavaCompiler COMPILER = ToolProvider.getSystemJavaCompiler();
    static final StandardJavaFileManager FILES = COMPILER.getStandardFileManager(null, null, StandardCharsets.UTF_8);
    static final Set<String> CONTROL = Set.of("IF", "FOR_LOOP", "ENHANCED_FOR_LOOP", "WHILE_LOOP", "DO_WHILE_LOOP", "TRY", "SWITCH", "SWITCH_EXPRESSION", "SYNCHRONIZED");
    static class Source extends SimpleJavaFileObject {
        final String code;
        Source(String code) { super(URI.create("string:///SATD.java"), Kind.SOURCE); this.code = code; }
        public CharSequence getCharContent(boolean ignore) { return code; }
    }
    static class Shape extends TreeScanner<Void, Void> {
        final Map<String,Integer> nodes = new TreeMap<>();
        final Set<String> calls = new TreeSet<>(), control = new TreeSet<>(), names = new TreeSet<>();
        int methods = 0;
        public Void visitMethod(MethodTree n, Void p) {
            methods++; return super.visitMethod(n,p);
        }
        public Void scan(Tree tree, Void p) {
            if (tree != null) {
                String kind = tree.getKind().name();
                nodes.merge(kind, 1, Integer::sum);
                if (CONTROL.contains(kind)) control.add(kind);
            }
            return super.scan(tree,p);
        }
        public Void visitMethodInvocation(MethodInvocationTree n, Void p) {
            calls.add(n.getMethodSelect().toString()); return super.visitMethodInvocation(n,p);
        }
        public Void visitNewClass(NewClassTree n, Void p) {
            calls.add("new " + n.getIdentifier()); return super.visitNewClass(n,p);
        }
        public Void visitIdentifier(IdentifierTree n, Void p) {
            names.add(n.getName().toString()); return super.visitIdentifier(n,p);
        }
        public Void visitMemberSelect(MemberSelectTree n, Void p) {
            names.add(n.getIdentifier().toString()); return super.visitMemberSelect(n,p);
        }
        public Void visitVariable(VariableTree n, Void p) {
            names.add(n.getName().toString()); return super.visitVariable(n,p);
        }
    }
    static Map<String,Object> parse(String code, String owner, String sourceLevel) throws Exception {
        DiagnosticCollector<JavaFileObject> diagnostics = new DiagnosticCollector<>();
        // Wrapping permits member snippets and arbitrary unresolved external types.
        JavacTask task = (JavacTask)COMPILER.getTask(new StringWriter(), FILES, diagnostics,
            List.of("-proc:none", "--source", sourceLevel, "-Xlint:none"), null,
            List.of(new Source("class " + owner + " {\n" + code + "\n}")));
        CompilationUnitTree unit = task.parse().iterator().next();
        List<String> errors = diagnostics.getDiagnostics().stream()
            .filter(d -> d.getKind() == Diagnostic.Kind.ERROR).map(d -> d.getCode()).toList();
        List<? extends Tree> members = ((ClassTree)unit.getTypeDecls().get(0)).getMembers();
        Shape shape = new Shape();
        for (Tree t: members) shape.scan(t,null);
        boolean one = members.size() == 1 && members.get(0) instanceof MethodTree;
        boolean body = one && ((MethodTree)members.get(0)).getBody() != null;
        Map<String,Object> r = new LinkedHashMap<>();
        r.put("parsed", errors.isEmpty());
        r.put("complete", errors.isEmpty() && one); // Includes legal abstract/native declarations.
        r.put("method_body", body);
        r.put("contains_method", shape.methods > 0);
        r.put("source_level", sourceLevel);
        r.put("nodes", errors.isEmpty() ? shape.nodes : Map.of());
        r.put("calls", errors.isEmpty() ? shape.calls : Set.of());
        r.put("control", errors.isEmpty() ? shape.control : Set.of());
        r.put("names", errors.isEmpty() ? shape.names : Set.of());
        r.put("parse_errors", errors);
        r.put("wrapper_owner", owner);
        return r;
    }
    static Map<String,Object> analyze(String code) throws Exception {
        Context context = new Context();
        Log.instance(context).setWriters(new PrintWriter(new StringWriter()));
        Log.instance(context).useSource(new Source(code));
        com.sun.tools.javac.parser.Scanner lexer = ScannerFactory.instance(context).newScanner(code, true);
        List<List<Object>> tokens = new ArrayList<>();
        Set<String> owners = new LinkedHashSet<>(); owners.add("__SATD__");
        int last = 0; String previous = ""; Tokens.TokenKind previousKind = null;
        lexer.nextToken();
        while (lexer.token().kind != Tokens.TokenKind.EOF) {
            Tokens.Token t = lexer.token();
            addComments(code.substring(last,t.pos), tokens);
            String text = code.substring(t.pos,t.endPos);
            if (t.kind == Tokens.TokenKind.LPAREN && (previousKind == Tokens.TokenKind.IDENTIFIER || previousKind == Tokens.TokenKind.UNDERSCORE)) owners.add(previous);
            tokens.add(List.of(t.kind.name(),text));
            previous = text; previousKind = t.kind; last = t.endPos;
            lexer.nextToken();
        }
        addComments(code.substring(last),tokens);
        boolean lexed = Log.instance(context).nerrors == 0;
        Map<String,Object> best = null;
        for (String owner : owners) {
            Map<String,Object> candidate = parse(code, owner, "21");
            List<?> errors = (List<?>)candidate.get("parse_errors");
            // Old corpora legally use '_' as an identifier. Retry the unmodified
            // snippet under Java8 only for this explicitly diagnosed version issue.
            if (!errors.isEmpty() && tokens.stream().anyMatch(t -> t.get(0).equals("UNDERSCORE")) &&
                    errors.stream().allMatch(e -> Set.of("compiler.err.underscore.as.identifier", "compiler.err.preview.feature.disabled.plural").contains(e))) {
                Map<String,Object> legacy = parse(code, owner, "8");
                if (Boolean.TRUE.equals(legacy.get("parsed"))) candidate = legacy;
            }
            if (best == null || ((List<?>)candidate.get("parse_errors")).size() < ((List<?>)best.get("parse_errors")).size()) best = candidate;
            if (Boolean.TRUE.equals(candidate.get("parsed"))) { best=candidate; break; }
        }
        best.put("lexed",lexed);
        best.put("tokens",tokens);
        return best;
    }
    static void addComments(String gap, List<List<Object>> tokens) {
        java.util.regex.Matcher m = java.util.regex.Pattern.compile("//[^\\r\\n]*|/\\*[\\s\\S]*?\\*/").matcher(gap);
        while (m.find()) tokens.add(List.of("COMMENT",m.group()));
    }
    static String json(Object o) {
        if (o == null) return "null";
        if (o instanceof Boolean || o instanceof Number) return o.toString();
        if (o instanceof Map<?,?> m) {
            List<String> entries = new ArrayList<>();
            m.forEach((k,v)->entries.add(json(k.toString())+":"+json(v)));
            return "{"+String.join(",",entries)+"}";
        }
        if (o instanceof Collection<?> c) return "["+String.join(",",c.stream().map(SatdJavaFrontend::json).toList())+"]";
        StringBuilder s=new StringBuilder("\"");
        for(char c:o.toString().toCharArray()) {
            switch(c) {
                case '"': s.append("\\\""); break;
                case '\\': s.append("\\\\"); break;
                case '\n': s.append("\\n"); break;
                case '\r': s.append("\\r"); break;
                case '\t': s.append("\\t"); break;
                default: if(c<32) s.append(String.format("\\u%04x",(int)c)); else s.append(c);
            }
        }
        return s.append('"').toString();
    }
    public static void main(String[] args) throws Exception {
        BufferedReader in=new BufferedReader(new InputStreamReader(System.in,StandardCharsets.UTF_8));
        for(String line;(line=in.readLine())!=null;) {
            try { System.out.println(json(analyze(new String(Base64.getDecoder().decode(line),StandardCharsets.UTF_8)))); }
            catch(Exception e) { System.out.println(json(Map.of("frontend_error",e.toString()))); }
            System.out.flush();
        }
        FILES.close();
    }
}
