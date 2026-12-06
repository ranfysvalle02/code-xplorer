"""Language-aware code parsing: structure extraction, action tagging, and a
line-window fallback so that *every* file in a repo gets indexed, not just
Python/JS/TS.
"""
import ast
import copy
import os
import re

# --- Scan filters ---
# `.xplorer` holds generated context packs (context.md / PROMPT.txt); never
# feed our own output back into a scan.
IGNORE_DIRS = {'.git', '.github', '__pycache__', 'node_modules', 'venv', '.venv',
               '.vscode', 'build', 'dist', 'docs', '.idea', '.next', 'target',
               '.mypy_cache', '.pytest_cache', 'vendor', '.xplorer'}
IGNORE_EXTS = {'.pyc', '.log', '.env', '.ds_store', '.tmp', '.swo', '.swp', '.lock',
               '.map', '.min.js', '.min.css'}
BINARY_EXTS = {'.png', '.jpg', '.jpeg', '.gif', '.ico', '.zip', '.gz', '.pdf',
               '.exe', '.dll', '.so', '.webp', '.svg', '.woff', '.woff2', '.ttf',
               '.mp4', '.mp3', '.wav', '.bin', '.dylib', '.class', '.jar'}

STRUCTURE_EXTS = {'.py', '.js', '.jsx', '.ts', '.tsx'}


# --- Action Tagging Definitions ---
ACTION_DEFINITIONS = {
    'data-storage': {
        'imports': {
            'sqlalchemy', 'django', 'pymongo', 'psycopg2', 'mysql', 'sqlite3', 'redis', 'cassandra',
            'motor', 'asyncpg', 'peewee', 'dataset', 'records', 'aiosqlite', 'tortoise', 'pony',
            'mongoose', 'sequelize', 'prisma', 'typeorm', 'knex', 'slonik', 'pg', 'mysql2', 'ioredis'
        },
        'regex': re.compile(r"""
            \b(Model|Base|Document|EmbeddedDocument)\b\s*\(         |
            class\s+\w+\(models\.Model\):                            |
            db\.session\.(query|add|commit|execute|flush)            |
            \.objects\.(filter|get|all|create)                       |
            \.collection\s*\[\s*['"]                                 |
            \.collection\s*\(\s*['"]                                 |
            \b(create_engine|declarative_base|sessionmaker)\b\s*\(   |
            \b(Column|String|Integer|Float|Boolean|ForeignKey|relationship|backref)\b\s*\( |
            \b(execute|executemany|fetchone|fetchall)\b\s*\(         |
            redis\.Redis\(|redis\.StrictRedis\(                        |
            new\s+(mongoose|Sequelize)\.Schema\s*\(                  |
            new\s+PrismaClient\s*\(                                  |
            \.prisma\.\w+\.(findUnique|findMany|create)              |
            @(Entity|Table|PrimaryGeneratedColumn|Column)\(          |
            \b(createConnection|getManager|getRepository)\b\s*\(     |
            Sequelize\.define\s*\(                                   |
            knex\.schema\.                                          |
            db\.collection\s*\(                                      |
            \.connect\s*\(\s*['"](postgres|mongodb|mysql):
        """, re.IGNORECASE | re.VERBOSE)
    },
    'network-request': {
        'imports': {
            'requests', 'aiohttp', 'httpx', 'urllib3', 'urllib', 'fastapi', 'flask', 'django', 'sanic', 'tornado',
            'axios', 'got', 'superagent', 'node-fetch', 'express', 'koa', 'fastify', 'hapi'
        },
        'regex': re.compile(r"""
            \b(requests|httpx)\.(get|post|put|delete|request)\s*\(    |
            aiohttp\.ClientSession                                  |
            urllib\.request\.urlopen                                |
            @(app|api|router)\.(get|post|put|delete)\s*\(\s*['"]      |
            app\.route\s*\(\s*['"]                                   |
            \bfetch\s*\(                                             |
            \b(axios|got|superagent)\.(get|post|put|delete)           |
            (app|router)\.(get|post|put|delete|use)\s*\(\s*['"]       |
            express\.Router                                          |
            http\.createServer
        """, re.IGNORECASE | re.VERBOSE)
    },
    'file-io': {
        'imports': {
            'os', 'shutil', 'pathlib', 'io', 'tempfile',
            'fs', 'path'
        },
        'regex': re.compile(r"""
            \bopen\s*\(                                              |
            \b(os\.path|pathlib\.Path)                               |
            \b(shutil|tempfile)\.                                    |
            \.(read|write|read_csv|to_csv)\(                         |
            \bfs\.(readFile|writeFile|readFileSync|writeFileSync|createReadStream|promises) |
            path\.(join|resolve|dirname)
        """, re.IGNORECASE | re.VERBOSE)
    }
}


class PythonCodeParser(ast.NodeVisitor):
    """A robust AST parser for Python."""
    def __init__(self):
        self.structure = []

    def visit_FunctionDef(self, node):
        self.structure.append({'name': node.name, 'type': 'function', 'start_line': node.lineno, 'end_line': node.end_lineno})
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node):
        self.visit_FunctionDef(node)

    def visit_ClassDef(self, node):
        self.structure.append({'name': node.name, 'type': 'class', 'start_line': node.lineno, 'end_line': node.end_lineno})
        self.generic_visit(node)


def _parse_python_structure(content):
    try:
        tree = ast.parse(content)
        parser = PythonCodeParser()
        parser.visit(tree)
        return sorted(parser.structure, key=lambda x: x['start_line'])
    except SyntaxError:
        return []


def _parse_js_ts_structure(content):
    structure = []
    pattern = re.compile(
        r"""
        ^
        \s*
        (?:export\s+)?
        (?:default\s+)?
        (?:async\s+)?
        (?:
            (?:function(?:\s+\*)?|class|interface|type)\s+
            (?P<name1>[\w\$]+)
            |
            (?:const|let|var)\s+
            (?P<name2>[\w\$]+)\s*[:=]
        )
        """,
        re.MULTILINE | re.VERBOSE
    )

    for match in pattern.finditer(content):
        name = match.group('name1') or match.group('name2')
        if not name:
            continue
        line_number = content.count('\n', 0, match.start()) + 1
        full_match_text = match.group(0)
        item_type = 'function'
        if 'class' in full_match_text:
            item_type = 'class'
        elif 'interface' in full_match_text:
            item_type = 'interface'
        elif 'type' in full_match_text:
            item_type = 'interface'
        structure.append({'name': name, 'type': item_type, 'start_line': line_number})

    return sorted(structure, key=lambda x: x['start_line'])


def get_imports_from_content(content, file_path):
    """Extract imported top-level modules from file content."""
    imports = set()
    ext = os.path.splitext(file_path)[1].lower()

    if ext == '.py':
        py_pattern = re.compile(r'^\s*(?:from\s+([^\s.]+)|import\s+([^\s.]+))', re.MULTILINE)
        for match in py_pattern.finditer(content):
            module = (match.group(1) or match.group(2))
            if module:
                imports.add(module.split('.')[0])
    elif ext in ['.js', '.jsx', '.ts', '.tsx']:
        js_pattern = re.compile(r'(?:import|from|require)\s*\(?\s*[\'"]([^\'"]+)[\'"]')
        for match in js_pattern.finditer(content):
            module_name = match.group(1)
            if module_name and not module_name.startswith(('.', '/')):
                if module_name.startswith('@'):
                    parts = module_name.split('/')
                    if len(parts) > 0:
                        imports.add(parts[0][1:])
                    if len(parts) > 1:
                        imports.add(parts[1])
                else:
                    imports.add(module_name.split('/')[0])
    return imports


def get_import_header(content, file_path, max_lines=40):
    """Return the raw import/require lines from the top of a file, as a compact
    string. Used to give the LLM dependency context when analyzing a snippet."""
    ext = os.path.splitext(file_path)[1].lower()
    lines = content.splitlines()
    header = []
    if ext == '.py':
        for line in lines:
            stripped = line.strip()
            if stripped.startswith(('import ', 'from ')):
                header.append(stripped)
            if len(header) >= max_lines:
                break
    elif ext in ['.js', '.jsx', '.ts', '.tsx']:
        for line in lines[:120]:
            stripped = line.strip()
            if stripped.startswith(('import ', 'const ', 'require', 'export ')) and \
               ('require(' in stripped or 'from ' in stripped or stripped.startswith('import ')):
                header.append(stripped)
            if len(header) >= max_lines:
                break
    return "\n".join(header)


def analyze_content_for_tags(content, imports):
    tags = set()
    for tag, definition in ACTION_DEFINITIONS.items():
        if not imports.isdisjoint(definition['imports']):
            tags.add(tag)
        if definition['regex'].search(content):
            tags.add(tag)
    return sorted(list(tags))


def parse_code_structure(file_path, content):
    """Dispatcher: select parser, get imports, assign tags."""
    ext = os.path.splitext(file_path)[1].lower()
    structure = []

    if ext == '.py':
        structure = _parse_python_structure(content)
    elif ext in ['.js', '.jsx', '.ts', '.tsx']:
        structure = _parse_js_ts_structure(content)

    all_imports = get_imports_from_content(content, file_path)
    file_level_tags = set(analyze_content_for_tags(content, all_imports))

    for item in structure:
        item_code = extract_code_block(content, item['start_line'], item.get('end_line'), ext)
        item_tags = analyze_content_for_tags(item_code, all_imports)
        item['tags'] = item_tags
        file_level_tags.update(item_tags)

    return structure, sorted(list(file_level_tags))


def extract_code_block(content, start_line, end_line=None, file_ext='.js'):
    """Extract a full code block via end_line (AST) or brace/indentation counting."""
    lines = content.splitlines()
    start_line_idx = start_line - 1

    if start_line_idx >= len(lines) or start_line_idx < 0:
        return ""

    if end_line is not None and end_line <= len(lines):
        return '\n'.join(lines[start_line_idx: end_line])

    if file_ext == '.py':
        initial_indent = len(lines[start_line_idx]) - len(lines[start_line_idx].lstrip(' '))
        block_lines = [lines[start_line_idx]]
        for i in range(start_line_idx + 1, len(lines)):
            line = lines[i]
            if not line.strip():
                block_lines.append(line)
                continue
            current_indent = len(line) - len(line.lstrip(' '))
            if current_indent > initial_indent:
                block_lines.append(line)
            else:
                break
        return '\n'.join(block_lines)
    else:
        block_lines = []
        brace_count = 0
        in_block = False
        for i in range(start_line_idx, len(lines)):
            line = lines[i]
            block_lines.append(line)
            brace_count += line.count('{')
            brace_count -= line.count('}')
            if brace_count > 0:
                in_block = True
            if in_block and brace_count <= 0:
                break
            if i == start_line_idx and '=>' in line and not line.strip().endswith('{'):
                break
        return '\n'.join(block_lines)


def line_window_snippets(content, window=60, overlap=15):
    """Fallback 'structure' for files we can't parse (Go, Rust, Markdown, YAML,
    etc.). Splits the file into overlapping line windows so every file still
    produces searchable, embeddable snippets.

    Returns a list of dicts shaped like the structure items from the real
    parsers: {name, type, start_line, end_line, tags}.
    """
    lines = content.splitlines()
    n = len(lines)
    if n == 0:
        return []

    snippets = []
    step = max(1, window - overlap)
    start = 0
    part = 1
    while start < n:
        end = min(n, start + window)
        snippets.append({
            'name': f'lines_{start + 1}_{end}' if n > window else 'file_contents',
            'type': 'block',
            'start_line': start + 1,
            'end_line': end,
            'tags': [],
        })
        part += 1
        if end >= n:
            break
        start += step
    return snippets


def iter_python_statements(tree):
    """Yield every statement in a module, descending only through statement
    bodies (defs, classes, if/for/while/try/with/match). Much cheaper than
    ast.walk, which also visits every expression node."""
    stack = list(reversed(getattr(tree, 'body', [])))
    while stack:
        node = stack.pop()
        yield node
        children = []
        for attr in ('body', 'orelse', 'finalbody'):
            children.extend(getattr(node, attr, None) or [])
        for handler in getattr(node, 'handlers', None) or []:
            children.extend(handler.body)
        for case in getattr(node, 'cases', None) or []:
            children.extend(case.body)
        stack.extend(reversed(children))


def _python_structure_from_tree(tree):
    structure = []
    for node in iter_python_statements(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            structure.append({'name': node.name, 'type': 'function',
                              'start_line': node.lineno, 'end_line': node.end_lineno})
        elif isinstance(node, ast.ClassDef):
            structure.append({'name': node.name, 'type': 'class',
                              'start_line': node.lineno, 'end_line': node.end_lineno})
    return sorted(structure, key=lambda x: x['start_line'])


def get_structure_fast(file_path, content, py_tree=None):
    """Like get_structure_or_windows but without action tagging (the costly
    regex pass), for callers that only need units. Accepts a pre-parsed AST for
    Python so a file is parsed once."""
    ext = os.path.splitext(file_path)[1].lower()
    structure = []
    if ext == '.py':
        if py_tree is not None:
            structure = _python_structure_from_tree(py_tree)
        else:
            structure = _parse_python_structure(content)
    elif ext in ('.js', '.jsx', '.ts', '.tsx'):
        structure = _parse_js_ts_structure(content)
    return structure or line_window_snippets(content)


def get_structure_or_windows(file_path, content):
    """Return (structure, file_tags). For supported languages, uses the real
    parsers. For everything else, falls back to overlapping line windows so the
    file still gets indexed."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext in STRUCTURE_EXTS:
        structure, file_tags = parse_code_structure(file_path, content)
        if structure:
            return structure, file_tags
        # Parsed but empty (e.g. a script with only top-level statements):
        # fall through to windows so we still index it.
        windows = line_window_snippets(content)
        return windows, file_tags

    imports = get_imports_from_content(content, file_path)
    file_tags = analyze_content_for_tags(content, imports)
    return line_window_snippets(content), file_tags


def iter_repo_files(root):
    """Yield (relative_path, content) for every non-empty, non-binary text file
    under `root`, honoring the same ignore rules as a scan."""
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            # Dotfiles like `.env` have no extension per splitext; match the name too.
            if ext in IGNORE_EXTS or ext in BINARY_EXTS or name.lower() in IGNORE_EXTS:
                continue
            full = os.path.join(dirpath, name)
            try:
                with open(full, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
            except Exception:
                continue
            if not content.strip():
                continue
            yield os.path.relpath(full, root), content


# --- Skeletons: signatures + contracts without bodies ---------------------
_SKELETON_DOC_CHARS = 160
_SKELETON_ASSIGN_CHARS = 140
_BRACE_LANG_EXTS = {'.go', '.rs', '.java', '.kt', '.kts', '.cs', '.swift', '.scala',
                    '.c', '.h', '.cc', '.cpp', '.hpp', '.php', '.rb', '.dart'}
_GENERIC_DECL_RE = re.compile(
    r"^\s*(?:(?:pub(?:\([^)]*\))?|public|private|protected|internal|static|final|abstract|"
    r"export|async|override|open|data|sealed|inline|extern|unsafe|virtual|const)\s+)*"
    r"(?:func|fn|def|class|struct|interface|trait|impl|enum|type|module|object|protocol|"
    r"extension|record|fun)\b")


def _short_docstring(node):
    doc = ast.get_docstring(node, clean=True)
    if not doc:
        return None
    first = doc.strip().split("\n\n")[0].replace("\n", " ").strip()
    if len(first) > _SKELETON_DOC_CHARS:
        first = first[:_SKELETON_DOC_CHARS].rstrip() + "..."
    return ast.Expr(value=ast.Constant(value=first))


def _py_skeleton_stmt(node, in_class=False):
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return node
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        if isinstance(node, ast.AnnAssign) and node.value is None:
            return node
        try:
            if len(ast.unparse(node)) <= _SKELETON_ASSIGN_CHARS:
                return node
        except Exception:
            return None
        clone = copy.copy(node)
        clone.value = ast.Constant(value=...)
        return clone
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        clone = copy.copy(node)
        doc = _short_docstring(node)
        clone.body = ([doc] if doc else []) + [ast.Expr(value=ast.Constant(value=...))]
        return clone
    if isinstance(node, ast.ClassDef):
        clone = copy.copy(node)
        body = []
        doc = _short_docstring(node)
        if doc:
            body.append(doc)
        for child in node.body:
            if isinstance(child, ast.Expr) and isinstance(getattr(child, 'value', None), ast.Constant) \
                    and isinstance(child.value.value, str):
                continue  # docstring handled above
            s = _py_skeleton_stmt(child, in_class=True)
            if s is not None:
                body.append(s)
        clone.body = body or [ast.Expr(value=ast.Constant(value=...))]
        return clone
    if isinstance(node, ast.Try) and not in_class:
        # Keep guarded imports (try: import x / except ImportError: x = None).
        try:
            if all(isinstance(s, (ast.Import, ast.ImportFrom, ast.Assign, ast.Pass))
                   for s in node.body) and len(ast.unparse(node)) <= 400:
                return node
        except Exception:
            return None
    return None


def _python_skeleton(content):
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return None
    body = []
    doc = _short_docstring(tree)
    if doc:
        body.append(doc)
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(getattr(node, 'value', None), ast.Constant) \
                and isinstance(node.value.value, str):
            continue
        s = _py_skeleton_stmt(node)
        if s is not None:
            body.append(s)
    if not body:
        return None
    try:
        return ast.unparse(ast.Module(body=body, type_ignores=[])).strip() + "\n"
    except Exception:
        return None


def _signature_until_body(lines, start_idx, max_lines=6):
    """Collect a declaration's signature lines, stopping at its body opener."""
    sig = []
    for i in range(start_idx, min(len(lines), start_idx + max_lines)):
        line = lines[i]
        if '{' in line:
            sig.append(line[:line.index('{')].rstrip() + ' { ... }')
            return sig
        if '=>' in line:
            sig.append(line[:line.index('=>') + 2].rstrip() + ' ...')
            return sig
        sig.append(line.rstrip())
        if line.rstrip().endswith(';'):
            return sig
    return sig


_JS_METHOD_RE = re.compile(
    r"^\s+(?:public\s+|private\s+|protected\s+|static\s+|async\s+|readonly\s+|get\s+|set\s+)*"
    r"(?!if\b|for\b|while\b|switch\b|catch\b|return\b|function\b)[\w$]+\s*(?:<[^>]*>)?\s*\([^;]*\)\s*(?::\s*[^{=;]+)?\{\s*$")


def _js_ts_skeleton(content):
    lines = content.splitlines()
    out = []
    i = 0
    # Imports (including multi-line `import { a,\n b } from 'x'`).
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith('import ') or re.match(r"(?:const|let|var)\s+[\w${}\s,]+=\s*require\(", s) \
                or s.startswith('export * ') or (s.startswith('export {') and 'from' in s):
            block = [lines[i]]
            while ('from' not in lines[i] and not lines[i].rstrip().endswith(';')
                   and s.startswith('import ') and i + 1 < len(lines) and len(block) < 30):
                i += 1
                block.append(lines[i])
            out.extend(block)
        i += 1
    if out:
        out.append("")

    for item in _parse_js_ts_structure(content):
        start = item['start_line'] - 1
        if item['type'] == 'interface':
            block = extract_code_block(content, item['start_line'], None, '.ts').splitlines()
            if len(block) > 40:
                block = block[:40] + ['  // ...']
            out.extend(block)
        else:
            sig = _signature_until_body(lines, start)
            if item['type'] == 'class':
                if sig and sig[-1].endswith(' { ... }'):
                    sig[-1] = sig[-1][:-len(' { ... }')] + ' {'
                out.extend(sig)
                block = extract_code_block(content, item['start_line'], None, '.ts').splitlines()
                for line in block[1:]:
                    if _JS_METHOD_RE.match(line):
                        out.append(line[:line.rindex('{')].rstrip() + ' { ... }')
                out.append('}')
            else:
                out.extend(sig)
        out.append("")
    text = "\n".join(out).strip()
    return text + "\n" if text else None


def _generic_skeleton(content):
    lines = content.splitlines()
    out = []
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith(('import ', 'use ', 'package ', '#include', 'require ', 'using ')):
            out.append(line.rstrip())
        elif _GENERIC_DECL_RE.match(line):
            out.extend(_signature_until_body(lines, i, max_lines=4))
    text = "\n".join(out).strip()
    return text + "\n" if text else None


def extract_skeleton(file_path, content):
    """Return a signatures-only view of a file (imports, constants, class/def
    headers, types, short docstrings; bodies elided as `...`), or None when the
    language isn't supported. Skeletons give an LLM exact API contracts at a
    fraction of the tokens of the full file."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.py':
        return _python_skeleton(content)
    if ext in {'.js', '.jsx', '.ts', '.tsx', '.mjs', '.cjs'}:
        return _js_ts_skeleton(content)
    if ext in _BRACE_LANG_EXTS:
        return _generic_skeleton(content)
    return None
