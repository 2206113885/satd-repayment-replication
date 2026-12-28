import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import com.sun.tools.javac.parser.ScannerFactory;
import com.sun.tools.javac.parser.Tokens;
import com.sun.tools.javac.util.Context;
import com.sun.tools.javac.util.Log;

/** Independent native lexer proof after a compiler parser assertion. */
public class JavaCandidateRecoveryProbe {
    public static void main(String[] args) throws Exception {
        String code = new String(System.in.readAllBytes(), StandardCharsets.UTF_8);
        Context context = new Context();
        Log.instance(context).setWriters(new PrintWriter(new StringWriter()));
        Log.instance(context).useSource(new SatdJavaFrontend.Source(code));
        var lexer = ScannerFactory.instance(context).newScanner(code, true);
        List<List<Object>> tokens = new ArrayList<>();
        int last = 0;
        lexer.nextToken();
        while (lexer.token().kind != Tokens.TokenKind.EOF) {
            Tokens.Token token = lexer.token();
            SatdJavaFrontend.addComments(code.substring(last, token.pos), tokens);
            tokens.add(List.of(token.kind.name(), code.substring(token.pos, token.endPos)));
            last = token.endPos;
            lexer.nextToken();
        }
        SatdJavaFrontend.addComments(code.substring(last), tokens);
        System.out.println(SatdJavaFrontend.json(Map.of(
            "lexed", Log.instance(context).nerrors == 0, "tokens", tokens)));
    }
}
