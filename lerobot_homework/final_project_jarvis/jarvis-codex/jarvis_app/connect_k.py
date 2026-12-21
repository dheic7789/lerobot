"""可配置的方格棋规则。棋色由视觉层分组，规则层只看 O / X。"""
from dataclasses import dataclass
from functools import lru_cache
import re


MAX_SIZE = 19


@dataclass(frozen=True)
class Rules:
    n: int = 3
    k: int = 3

    def __post_init__(self):
        if type(self.n) is not int or not 2 <= self.n <= MAX_SIZE:
            raise ValueError(f"棋盘每边支持 2 到 {MAX_SIZE} 格")
        if type(self.k) is not int or not 2 <= self.k <= self.n:
            raise ValueError(f"{self.n}×{self.n} 棋盘的连子数应在 2 到 {self.n} 之间")

    @property
    def label(self):
        return f"{self.n}×{self.n} · {self.k} 子连胜"

    @property
    def empty(self):
        return ("",) * (self.n ** 2)

    @lru_cache(maxsize=48)
    def lines(self):
        result = []
        for dr,dc in ((0,1),(1,0),(1,1),(1,-1)):
            for r in range(self.n):
                for c in range(self.n):
                    if (0 <= r+dr*(self.k-1) < self.n and 0 <= c+dc*(self.k-1) < self.n):
                        result.append(tuple((r+dr*i)*self.n+c+dc*i for i in range(self.k)))
        return tuple(result)

    def choose(self, board):
        """优先取胜、封堵，再比较每格能延长和阻断的连线，平分时偏向中心。"""
        free = [i for i,v in enumerate(board) if not v]
        score = {i:0 for i in free}
        wins, blocks = set(), set()
        for line in self.lines():
            marks = [board[i] for i in line]
            x,o = marks.count("X"),marks.count("O")
            if x and o:
                continue
            for i in line:
                if board[i]:
                    continue
                if x == self.k-1:
                    wins.add(i)
                if o == self.k-1:
                    blocks.add(i)
                score[i] += (5 if x else 4) * 8 ** max(x,o)
        def priority(i):
            r,c=divmod(i,self.n)
            return (score[i],-((2*r-self.n+1)**2+(2*c-self.n+1)**2),-i)
        move = max(wins or blocks or free,key=priority)
        return move, (f"连成 {self.k} 子" if wins else "封住你的连线" if blocks else "争取更多连线机会")


DEFAULT = Rules()
_DIGITS = "零一二三四五六七八九"
_NUM = r"(?:[0-9]+|一?十[一二三四五六七八九]?|[零一二两三四五六七八九])"
_SIZE = re.compile(rf"({_NUM})(?:乘以|乘|×|x|\*)({_NUM})")
_EDGE = re.compile(rf"(?:棋盘(?:大小)?(?:设置为|设为|为|用|是)?|每边)({_NUM})(?:格|阶|行)?")
_WIN = re.compile(
    rf"({_NUM})(?:个|颗|枚)?(?:棋子|子)?(?:连成一条线|连成一线|连起来|连胜|连线|连珠|连赢|相连|连)"
    rf"(?:就算|就|算|即)?(?:获胜|赢|胜)?|(?:连成|连够|连|获胜条件是|胜利条件是)({_NUM})(?:个|颗|枚)?(?:棋子|子)?(?:就赢|获胜|算赢)?"
)
_FILL = re.compile(r"(?:请|我们|我要玩|我想玩|开始|玩|来|一局|下|把|改成|换成|设为|设置为|选择|大小|的|棋盘|棋局|规则|胜利条件|获胜条件|是|为|用|再|然后|吧|就赢|算赢|获胜|赢)*")


def number(s):
    s=s.replace("两","二")
    if s.isascii():
        return int(s)
    if len(s)==1 and s in _DIGITS:
        return _DIGITS.index(s)
    if re.fullmatch("一?十[一二三四五六七八九]?",s):
        return 10+(0 if s.endswith("十") else _DIGITS.index(s[-1]))
    raise ValueError("数字没听清，请说“五乘五，四子连胜”")


@dataclass(frozen=True)
class Settings:
    n: int | None = None
    k: int | None = None
    colors: object = None

    def resolve(self,current):
        n = current.n if self.n is None else self.n
        return Rules(n, min(current.k,n) if self.k is None else self.k)


def split_command(text):
    """拆分规则与配色，任何未解释片段都交由严格的配色解析器校验。"""
    s=re.sub(r"[\s，。,.！!、：:；;]+"," ",text.lower()).strip()
    s=re.sub(r"(?<=[0-9零一二两三四五六七八九十]) +(?=[0-9零一二两三四五六七八九十])","#",s).replace(" ","")
    if not re.search(_NUM,s):
        return None,None,s
    sizes, goals = [], []
    def dimension(m):
        a,b=map(number,m.groups())
        if a!=b:
            raise ValueError("只支持正方形棋盘，请说“五乘五”")
        sizes.append(a)
        return "#"
    def goal(m):
        goals.append(number(m[1] or m[2]))
        return "#"
    def edge(m):
        sizes.append(number(m[1]))
        return "#"
    s=re.sub(rf"(?:获胜|胜利)条件是(?={_NUM}(?:个|颗|枚)?(?:棋子|子)?(?:连|相连))", "", s)
    s=_SIZE.sub(dimension,s)
    if sizes and re.search(r"#子连",s):
        raise ValueError("没听清连子数，请分两次说棋盘和连胜条件")
    if not sizes:
        s=_EDGE.sub(edge,s)
    s=_WIN.sub(goal,s)
    if len(sizes)>1 or len(goals)>1 or not (sizes or goals):
        raise ValueError("请只说一组规则，例如“五乘五，四子连胜”")
    parts=[]
    for frag in s.split("#"):
        if not _FILL.fullmatch(frag):
            frag=re.sub(r"^(?:的)?(?:棋盘|棋局)(?:然后)?(?=我|你|机械臂|机器人)","",frag)
            parts.append(frag)
    return (sizes[0] if sizes else None,goals[0] if goals else None,"".join(parts))
