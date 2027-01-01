"""Bounded numeric rule interpreter. Python syntax is parsed as data only."""
import ast
import math
import operator
import re

MAX_BYTES = 8192
MAX_NODES = 420
SENSOR = frozenset(
    "t dt command_mps x y z world_vx world_vy roll pitch vx vy wx wy wz heading "
    "left_n right_n speed phase walk crouch m0 m1 m2 m3 m4 m5 m6 m7".split()
)
EXTRA = {
    "sense": "command",
    "phase": "contact_scale stance_load swing_load rising wave slope side",
    "leg": "sign i swing stance load_blend lift stride hip_roll hip_pitch hip_yaw "
           "knee_target ankle_pitch ankle_roll pitch_error speed_error lateral yaw_error",
    "waist": "waist_yaw waist_roll waist_pitch pitch_error yaw_error",
}
WRITES = {
    "sense": "command m0 m1 m2 m3 m4 m5 m6 m7",
    "phase": "contact_scale",
    "leg": "hip_pitch hip_roll hip_yaw knee_target ankle_pitch ankle_roll",
    "waist": "waist_yaw waist_roll waist_pitch",
}
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv}
COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
           ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_}


class RuleError(ValueError):
    pass


def clamp(x, low, high):
    return min(high, max(low, x))


CALLS = {"abs": (abs, 1), "sin": (math.sin, 1), "cos": (math.cos, 1),
         "min": (min, 2), "max": (max, 2), "clip": (clamp, 3)}


def bounded(x):
    if not math.isfinite(x) or abs(x) > 1e6:
        raise RuleError("intermediate outside finite numeric range")
    return x


def name_allowed(name, names):
    return name in names or re.fullmatch(r"tmp_[a-z0-9_]{1,24}", name) is not None


def expression(node, names):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
        if abs(node.value) > 1e4 or not math.isfinite(node.value):
            raise RuleError("literal outside numeric range")
        return lambda env: node.value
    if isinstance(node, ast.Name) and name_allowed(node.id, names):
        return lambda env: env[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        operand, operation = expression(node.operand, names), UNARY[type(node.op)]
        return lambda env: operation(operand(env))
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left, right = expression(node.left, names), expression(node.right, names)
        operation = BINARY[type(node.op)]
        return lambda env: bounded(operation(left(env), right(env)))
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
        left, right = expression(node.left, names), expression(node.comparators[0], names)
        operation = COMPARE[type(node.ops[0])]
        return lambda env: operation(left(env), right(env))
    if isinstance(node, ast.BoolOp) and type(node.op) in (ast.And, ast.Or):
        operands = [expression(item, names) for item in node.values]
        reduce = all if isinstance(node.op, ast.And) else any
        return lambda env: reduce(child(env) for child in operands)
    if isinstance(node, ast.IfExp):
        test, yes, no = (expression(part, names) for part in (node.test, node.body, node.orelse))
        return lambda env: yes(env) if test(env) else no(env)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in CALLS:
        function, arity = CALLS[node.func.id]
        if len(node.args) == arity and not node.keywords:
            args = [expression(item, names) for item in node.args]
            return lambda env: bounded(function(*(item(env) for item in args)))
    raise RuleError(f"disallowed expression {ast.dump(node)[:140]}")


def statements(nodes, names, writable):
    rules = []
    for node in nodes:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and name_allowed(node.targets[0].id, writable)):
            rhs, target = expression(node.value, names), node.targets[0].id
            rules.append(lambda env, rhs=rhs, target=target: env.__setitem__(target, rhs(env)))
        elif isinstance(node, ast.If):
            test = expression(node.test, names)
            yes = statements(node.body, names, writable)
            no = statements(node.orelse, names, writable)
            rules.append(lambda env, test=test, yes=yes, no=no: execute(yes if test(env) else no, env))
        else:
            raise RuleError(f"disallowed statement {ast.dump(node)[:140]}")
    return tuple(rules)


def execute(rules, env):
    for rule in rules:
        rule(env)


def compile_rules(source):
    if type(source) is not str or len(source.encode()) > MAX_BYTES:
        raise RuleError("source must be UTF-8 text within 8192 bytes")
    stages = {}
    try:
        tree = ast.parse(source, mode="exec")
        if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
            raise RuleError("source exceeds the AST limit")
        for stage in tree.body:
            if (not isinstance(stage, ast.FunctionDef) or stage.name not in EXTRA
                    or stage.name in stages or stage.decorator_list or stage.returns
                    or stage.type_comment or any(ast.iter_child_nodes(stage.args))):
                raise RuleError("expected unique, argument-free sense/phase/leg/waist blocks")
            names = SENSOR | frozenset(EXTRA[stage.name].split())
            writable = frozenset(WRITES[stage.name].split())
            stages[stage.name] = statements(stage.body, names, writable)
    except (SyntaxError, RecursionError, OverflowError, UnicodeError) as exc:
        raise RuleError(str(exc)) from exc
    return stages


def apply(stages, name, env):
    try:
        execute(stages.get(name, ()), env)
    except (ArithmeticError, KeyError, TypeError) as exc:
        raise RuleError(f"{name}: {type(exc).__name__}: {exc}") from exc
    return env
