"""Read-only, deterministic batch anomaly miner and residual toxicity auditor for novel-wash outputs.

Scans `*.edit_log.json`, optional sibling `*.wash_report.json`, and optional
`*.reader.txt` (plus `*.ai.txt` for exact original-line reconstruction) to detect:
- `lexicon_collision`: deletions colliding with protected modern/tech/name/idiom tokens,
  mined `proper_nouns`, or clean book-wide recurring prose words.
- `name_or_panel_damage`: deletions/clear_line ops touching chapter headings, LitRPG panels,
  Chinese years, I-Ching hexagrams, math/science expressions, or kaomoji.
- `density_outlier`: edit-rate statistical outliers, incomplete runs, LLM failures,
  high review ratios, corrupt logs, unreadable readers, or failed/quarantined wash reports.
- `residual_toxicity`: surviving PUA, replacement chars, confirmed attacks, piracy/deformed
  URLs on washed reader editions, or chapter-health defects.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
import tempfile
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from . import group_soup as _soup, inline_rules as _inline, profile as _profile, triage as _triage
from .contracts import (
    BookProfile,
    ChapterHealthSummary,
    ReportVerdict,
    WashReport,
    escape_json_line_separators,
)
from .edit_log import EditOp, is_chapter_heading
from .encoding import read_novel_file, split_physical_lines
from .profile import extract_features, profile_book

AUDIT_CATEGORIES: tuple[str, ...] = (
    "lexicon_collision",
    "name_or_panel_damage",
    "density_outlier",
    "residual_toxicity",
)
AUDIT_SEVERITIES: tuple[str, ...] = ("high", "medium", "low")

_VALID_CATEGORIES = frozenset(AUDIT_CATEGORIES)
_VALID_SEVERITIES = frozenset(AUDIT_SEVERITIES)
_SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}
_CATEGORY_PRIORITY = {
    "density_outlier": 0,
    "residual_toxicity": 1,
    "name_or_panel_damage": 2,
    "lexicon_collision": 3,
}

MAX_SAMPLE_CHARS = 160
_MAX_FILENAME_BYTES = 255
_MAX_SOURCE_FILE_BYTES = 50 * 1024 * 1024
_MAX_REPORT_SLUG_BYTES = _MAX_FILENAME_BYTES - len(".wash_report.json".encode("utf-8"))
_MAX_CLEAN_PROSE_CANDIDATES = 512
_TOP_DELETED_TOKENS_LIMIT = 30
_TOP_REASONS_LIMIT = 10
_MIN_BATCH_OUTLIER_RATE = 0.03

# ---- Bounded, ReDoS-safe compiled patterns ----

_PUA_RE = re.compile(r"[\ue000-\uf8ff]")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")
_LATIN_WORD_RE = re.compile(r"(?<![A-Za-z0-9._-])[A-Za-z][A-Za-z0-9._-]{1,23}(?![A-Za-z0-9_-])")

# Modern CJK-Latin, tech acronyms, frameworks/domains, and tone-marked pinyin.
_MODERN_LEXICON_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z])[A-Z](?:语言|盘|病毒|超|级|型|血型|罩杯|股|轮|站|座|区|栋|班|组|队|类|款|版|面|端|口|线|片|药|剂|针|菌|毒|星|城|市|国|省|号|射线|染色体|恤|形|光|歌|领)"
    r"|(?:维他命|维生素)[A-Za-z]\d{0,2}"
    r"|(?<![A-Za-z])(?:T恤|S形|X光|(?i:san值))"
    r"|(?<![A-Za-z0-9])(?:OK|ID|IP|TV|HR|PK|MV|CG|PV|HP|MP|QQ|AI|DNA|RNA|CPU|GPU|USB|KTV|ATM|ICU|CEO|CTO|CFO|COO|APP|BGM|NPC|VIP|BOSS|MVP|EXP|NBA|API|SDK|SQL|HTTP|HTTPS|HTML|CSS|JSON|XML|RAM|ROM|SSD|HDD|LED|LCD|GPS|SIM|PDF|PPT|DOC|MP3|MP4|BUFF|DEBUFF|XPS?|G[1-3]|5G|4G|3G|2D|3D|4K|8K)(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])(?:(?i:Wi-?Fi|iPhone|iPad|Android|Windows|Linux|macOS|Python|JavaScript|TypeScript|Java|Docker|GitHub|MySQL|Redis|Nginx)|Mr|Mrs|Ms|Dr|Prof|C\+\+|C#|K-12)(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9._-])(?:(?i:socket\.io|node\.js|vue\.js|react\.js|next\.js|nuxt\.js|three\.js|express\.js|angular\.js|backbone\.js|d3\.js|jquery\.js|asp\.net|deno\.js|bun\.js)|[A-Za-z][A-Za-z0-9_-]{1,20}\.(?i:js|ts|py|cpp|hpp|css|html|json|yaml|yml|toml|sql|sh))(?![A-Za-z0-9_-])"
    r"|[A-Za-z]{0,8}[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜüńňǹḿĀÁǍÀĒÉĚÈĪÍǏÌŌÓǑÒŪÚǓÙǕǗǙǛÜŃŇǸḾɑɡ][A-Za-z]{0,8}"
    r")"
)

# Legitimate CJK names containing financial numerals or "月怡".
_SURNAME_FIN_NAME_RE = re.compile(
    r"[张王李赵刘陈杨黄周吴徐孙胡朱高林何郭马罗梁宋郑谢韩唐冯于董萧程曹袁邓许傅沈曾彭吕苏卢蒋蔡贾丁魏薛叶阎余潘杜戴夏钟汪田任姜范方石姚谭廖邹熊金陆郝孔白崔康毛邱秦江史顾侯邵孟龙万段雷钱汤尹黎易常武乔贺赖龚文][伍肆柒陸]"
)
_TITLE_FIN_NAME_RE = re.compile(
    r"(?:伍|肆|柒|陆|陸)(?:大人|先生|小姐|少爷|公子|姑娘|长|号|爷|哥|姐|叔|伯|姨|娘|老|师|总|导)"
)
_YUEYI_NAME_RE = re.compile(r"[\u4e00-\u9fff]月怡|月怡姑娘")
_STRICT_FIN_NUMERALS = frozenset("壹貳贰叁叄肆伍陸柒捌玖")
_FIN_RUN_3_RE = re.compile(r"[壹貳贰叁叄肆伍陸柒捌玖]{3,}")
_FIN_WATERMARK_CAND_RE = re.compile(
    r"[壹貳贰叁叄肆伍陸柒捌玖](?:[·\-_~`^/|()（）:：,，\s]{0,2}[壹貳贰叁叄肆伍陸陆柒捌玖零〇0-9]){2,}"
)

# Curated multi-character legitimate CJK words and idioms prone to watermark-rule collision.
_PROTECTED_LEXICON_WORDS: frozenset[str] = frozenset(
    {
        "一蹴而就", "伍大人", "陆月怡", "月怡",
        "队伍", "入伍", "行伍", "军伍", "配伍", "落伍", "退伍", "为伍", "伍长",
        "酒肆", "茶肆", "市肆", "商肆", "肆意妄为", "肆无忌惮", "大肆", "放肆", "肆意", "肆虐",
        "壹号", "贰号", "叁号", "肆号", "伍号", "陆号", "柒号", "捌号", "玖号",
        "胡诌", "逡巡", "麇集", "镏金", "鸸鹋",
        "滴熘熘", "酸熘熘", "灰熘熘", "滑熘熘", "直熘熘", "圆熘熘", "黑熘熘", "光熘熘",
        "凌晨", "凌乱", "凌厉", "凌驾", "凌迟", "凌空", "欺凌", "盛气凌人",
        "灵魂", "生灵", "精灵", "机灵", "灵光", "威灵", "灵敏", "灵气", "灵力",
        "猛然", "猛地", "猛烈", "猛兽", "猛扑",
        "做梦", "梦境", "梦见", "梦里", "梦想", "噩梦", "美梦", "梦魇", "梦话", "春梦",
        "旧梦", "入梦", "发梦", "托梦", "圆梦", "如梦", "好梦", "梦到", "梦中",
        "败犬", "三条", "一起", "起来", "冷静", "群体", "群聊", "群众", "人群",
        "以前", "以后", "伊始", "零点", "零食", "零件", "零碎", "零星", "零下",
        "衣服", "衣襟", "衣裳", "医院", "医生", "医药", "仪式", "仪器",
        "其余", "其他", "其实", "奇葩", "奇怪", "好奇", "奇迹", "气味", "气氛", "气候",
        "企业", "企图", "起码", "起身", "起床", "起飞", "留恋", "留意", "停留",
    }
)
_PROTECTED_LEXICON_LENGTHS: tuple[int, ...] = tuple(sorted({len(w) for w in _PROTECTED_LEXICON_WORDS}, reverse=True))

# Chapter heading prefix & prose-tail guard.
_CHAPTER_PREFIX_RE = re.compile(
    r"^[ \t\u3000]*(?:"
    r"(?:\d{1,5}[.．、]\s*)?第\s*[零〇一二三四五六七八九十百千万两\d]+\s*章"
    r"|第\s*[零〇一二三四五六七八九十百千万两\d]+\s*[节回卷集部篇]"
    r"|(?:序章|楔子|尾声|番外|后记|完结感言|上架感言)"
    r")"
)
_CHAPTER_PROSE_TAIL_RE = re.compile(
    r"^(?:也|已经|都|就|是|的|里|里面|之后|过后|才|只|还|并|终于|说完|写完|结束)"
)

# LitRPG panels.
_LITRPG_PANEL_HEADER_RE = re.compile(
    r"[\[\【《<][^\]\】》>\r\n]{0,20}(?:属性|状态|系统|人物|个人|技能|装备|任务|境界|天赋)?面板[^\]\】》>\r\n]{0,12}[\]\】》>]"
    r"|(?:属性|状态|系统|人物|个人|技能)面板"
)
_LITRPG_LEVEL_RE = re.compile(
    r"(?<![A-Za-z])(?:Lv\.?\s*\d{1,4}|Level\s*\d{1,4})(?!\d)"
    r"(?:\s*[（(]\s*\d{1,6}\s*/\s*\d{1,6}\s*[）)])?(?![A-Za-z])",
    re.I,
)
_LITRPG_STAT_BAR_RE = re.compile(
    r"(?<![A-Za-z])"
    r"(?P<key>(?:(?i:HP|MP|SP|AP|EP|XP|EXP|ATK|DEF|STR|AGI|INT|VIT|DEX|LUK|CON|CHA|WIS))|(?-i:SAN)|(?i:SAN值))"
    r"(?:(?:\s*[:：=]\s*|\s+)\d{1,6}(?:\.\d+)?(?:\s*/\s*\d{1,6}(?:\.\d+)?)?|\d{1,6}(?:\.\d+)?\s*/\s*\d{1,6}(?:\.\d+)?)"
    r"(?!\d)"
)
_LITRPG_CJK_STAT_RE = re.compile(
    r"(?:经验值?|生命值?|血量|法力值?|蓝量|魔力值?|灵力值?|体力值?|耐力|精力|精神力?|"
    r"力量|敏捷|体质|智力|智慧|魅力|幸运|悟性|根骨|气血|真气|内力|防御力?|攻击力?|速度|暴击|"
    r"战力|战斗力|等级|境界|修为|熟练度|好感度|进度|积分|金币|银币|铜币|技能点|属性点)"
    r"\s*[:：]\s*(?:\d{1,6}(?:\.\d+)?(?:\s*/\s*\d{1,6}(?:\.\d+)?)?(?!\d)|[A-Za-z]{1,4}\d{1,4}(?!\d))"
)

# Chinese years & I-Ching hexagrams.
_CHINESE_YEAR_RE = re.compile(
    r"(?<![〇○零一二三四五六七八九壹贰貳叁叄肆伍陸陆柒捌玖])"
    r"(?:(?:一[八九]|二[〇○零])[〇○零一二三四五六七八九]{2}(?:年|(?![〇○零一二三四五六七八九]))"
    r"|[壹贰貳][玖捌柒陆陸〇○零一二三四五六七八九壹贰貳叁叄肆伍柒捌玖]{3}年)"
)
_HEXAGRAM_RE = re.compile(r"[\u4dc0-\u4dff\u2630-\u2637]+")

# Kaomoji (checked before math/Greek so Σ(ŎдŎ|||)ﾉﾉ and (￣ω￣=) classify as kaomoji).
_KAOMOJI_SPAN_RE = re.compile(
    r"(?:[Σ凸oO٩ヾヽ╮╭╰╯└┐┌┘\\/=<>~*]{1,4})?"
    r"[（(][^（）()\u4e00-\u9fff\r\n]{1,22}[）)]"
    r"(?:[ﾉノ╮╭╰╯oOو︵┻━┳\\/=<>~*]{1,6})?"
)
_KAOMOJI_HINT_CHARS = frozenset(
    "°ω∀•ᴗ▽ʖ￣╰╯┬╥┗┛∧╭╮﹏︵▂дДŎŏ⊙皿ﾟﾉノ✿≧≦ˊᗜˋ٩و凸┻┳━つ⊂´｀･"
)
_KAOMOJI_ASCII_FACE_RE = re.compile(
    r"^[（(](?:[TQX>_^\*oO;；\-=]{1,2}[._\-=▽皿ωдД]{1,2}[TQX<_^\*oO;；\-=]{1,2}|QAQ|TAT|TvT|QwQ|OwO|UwU|> <)[）)]$"
)
_KAOMOJI_DOMAIN_INNER_RE = re.compile(
    r"(?:https?://|www[.\u2022·．。]"
    r"|[A-Za-z0-9\-]{2,}(?:[.\u2022·．。][A-Za-z0-9\-]{2,}){1,4}"
    r"|[A-Za-z0-9\-]+[.\u2022·．。](?:com|net|org|cc|cn|vip|xyz|top|io|me|la|tv)(?![A-Za-z0-9]))",
    re.I,
)
_KAOMOJI_BULLET_BETWEEN_ASCII_RE = re.compile(r"[A-Za-z0-9][•·][A-Za-z0-9]")

# Math equations, exponents, Greek symbols & scientific units (strictly bounded).
_BBCODE_TAG_RE = re.compile(r"\[/?[A-Za-z]{1,12}(?:[=\s][^\]\r\n]{1,80})?\]")
_URL_SPAN_RE = re.compile(
    r"(?:https?://|www\.|t\.me/)[A-Za-z0-9._~:/?#\[\]@!$&'*+,;=%\-]{1,160}",
    re.I,
)
_SUPERSCRIPT_GROUP_RE = re.compile(r"[²³¹\u2070\u2074-\u2079]{3,}")
_EQUATION_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<lhs>[A-Za-z\u0370-\u03ff][A-Za-z0-9_]{0,16}(?:[ \t]{0,2}[\^+\-*/][ \t]{0,2}[A-Za-z0-9_.()]{1,12}){0,4})"
    r"[ \t]{0,2}(?:=|≈|≠|≤|≥)[ \t]{0,2}"
    r"(?P<rhs>[A-Za-z0-9_.\-+*/^()]{1,24}(?:[ \t]{0,2}[\^+\-*/][ \t]{0,2}[A-Za-z0-9_.()]{1,12}){0,4})"
    r"(?![A-Za-z0-9_])"
)
_MATH_EXPONENT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z0-9]{1,16}|\([^()\r\n]{1,20}\))\^(?:-?[A-Za-z0-9]{1,16}|\([^()\r\n]{1,20}\))"
)
_MATH_UNIT_GREEK_RE = re.compile(
    r"(?<![A-Za-z])(?:μm|μs|μg|μL|℃|℉)(?![A-Za-z])"
    r"|(?<=\d)[ \t]?(?:nm|mm|cm|km|mg|kg|mL|kHz|MHz|GHz|mV|kV|mA|kW|MW)(?![A-Za-z])"
    r"|[\u0370-\u03ff\u1f00-\u1fff]"
    r"|(?<=[A-Za-z0-9)\]\u0370-\u03ff])[²³¹\u2070\u2074-\u2079]{1,2}(?![²³¹\u2070\u2074-\u2079])"
)
_BLOCKED_EQ_PREFIXES = frozenset(
    {"q", "qq", "qun", "v", "vx", "wx", "vxin", "weixin", "wechat", "tg", "kk", "kou", "qqqun", "waiqun", "qunhao", "yueyi"}
)
_PURE_PINYIN_DIGIT_WORD_RE = re.compile(
    r"^(?:ling|liang|lin|jiu|san|shan|shi|liu|yao|er|yi|si|wu|qi|ba|bai|qian|wan|qun)+$",
    re.I,
)

# Unified ad / watermark / URL / BBCode / group-soup / superscript-run classifiers.
_STRICT_NON_NAME_SOUP_CJK = frozenset(
    "亻氿紦帬羣裠厁阾镹陾宭踆玐儛罒俬峮氵彡児侕箘轳鹨衤弌弍覇锍鏾栮翏"
)
_STRICT_NON_NAME_SOUP_CLASS = "".join(sorted(_STRICT_NON_NAME_SOUP_CJK))

_STRONG_AD_WATERMARK_RE = re.compile(
    r"(?:"
    # BBCode [img] blocks and tags
    r"\[img(?:[=\s][^\]]{0,80})?\][^\r\n]{0,240}?\[/img\]"
    r"|\[/?img(?:[=\s][^\]]{0,80})?\]"
    # Full URLs, www. links, t.me links, and dot/bullet-obfuscated www domains
    r"|(?:https?://|www\.|t\.me/)[A-Za-z0-9._~:/?#\[\]@!$&'*+,;=%\-]{1,160}"
    r"|www[.\u2022·．。][A-Za-z0-9\-]{2,32}(?:[.\u2022·．。][A-Za-z0-9\-]{2,16}){1,3}"
    # Known piracy site domains/aliases
    r"|(?<![A-Za-z0-9._-])(?:yeudusk|101kks|ujxsw|suimeng|biquge|lingdian|m\.lingdian|pan58|repanso|xiaoshuotxt|kziwx)(?:[.\u2022·．。][A-Za-z0-9\-]{2,16}){0,3}(?:/[A-Za-z0-9._~:/?#\[\]@!$&'*+,;=%\-]{0,120})?(?![A-Za-z0-9_-])"
    # Bare non-tech domains (excludes socket.io / asp.net / .js / .py / .html unless preceded by http:// or www.)
    r"|(?<![A-Za-z0-9._-])(?!(?:socket\.io|asp\.net)(?![A-Za-z0-9_-]))[A-Za-z0-9-]{2,32}\.(?:com|org|net|cc|la|cn|vip|xyz|top|me|tv)(?:/[A-Za-z0-9._~:/?#\[\]@!$&'*+,;=%\-]{0,120})?(?![A-Za-z0-9_-])"
    # Group / QQ / Q号 / VX / WX / Telegram CTAs (require 4+ digits/circled/@handle or explicit piracy-group marker)
    r"|(?:免费)?(?:加|进|入)?(?:QQ|Q|VX|WX|微信|威信|企鹅|扣扣)[ \t]*(?:免费)?(?:外群|书友群|交流群|资源群|中转群|内部群|群聊|群号|群|号)[:：\s#＃\-_]*(?:@[A-Za-z0-9_]{3,20}|[0-9\u2460-\u24ff\u2776-\u2793]{4,20})"
    r"|(?:免费(?:加|进|入)?|(?:加|进|入)?(?:QQ|Q|VX|WX|微信|威信|企鹅|扣扣)[ \t]*)(?:免费)?(?:外群|书友群|交流群|资源群|中转群|内部群)(?:聊|号)?[:：\s#＃\-_]*[@A-Za-z0-9_\u2460-\u24ff\u2776-\u2793]{0,20}"
    r"|(?:电报|Telegram)[ \t]*(?:频道|群|交流群|资源群|推书频道|小说频道|通知频道|官方频道|机器人)[:：\s#＃\-_]*(?:@[A-Za-z0-9_]{3,20}|(?:https?://)?t\.me/[A-Za-z0-9_/+]{3,32})"
    r"|(?:免费)?(?:加群|进群|入群|群号|月[（(]?费[#＃]?群)[:：\s#＃\-_]*[@A-Za-z0-9_\u2460-\u24ff\u2776-\u2793]{4,20}"
    r"|(?:免费)?(?:外群聊|免费外群|中转群|内部群|书友群|交流群|资源群|推书频道|小说频道)[:：\s#＃\-_]*[@A-Za-z0-9_\u2460-\u24ff\u2776-\u2793]{0,20}"
    r"|(?:进|加)外群|外群[:：\s#＃\-_]*[0-9\u2460-\u24ff\u2776-\u2793]{4,20}"
    # VIP / APP / site / promo boilerplate phrases
    r"|(?:本群)?(?:免费(?:提取)?|提取全网平台已购)[ \t]*VIP章节"
    r"|下载[ \t]*APP(?:免费阅读|免费看书|看书|阅读)?"
    r"|月漪(?:首发|整理|提醒您|免费外群|中转群|内部群|书友群|外群)?|月椅"
    r"|笔趣阁|搜书吧|顶点小说|飘天文学|尚香书院|飞卢小说网|全本小说网|零点看书|起点中文网|晋江文学城|番茄小说|七猫小说"
    r"|(?:一秒)?记住网址|首发网址|最新网址|永久地址|备用地址|最新地址|官方网址|发布页|防走丢|请收藏|免费阅读|手机阅读|无弹窗|免费看书"
    r"|看暴爽小说|独家签约小说|就上飞卢小说网|本小说及人物纯属虚构|如有雷同|纯属巧合|切勿模仿"
    r"|本文件来自|本书由|正在手打中|手打中[!！]{2,}|请稍[后候]刷新|本章未完|下一页继续阅读|请点击下一页"
    r"|pan\.(?:quark\.cn|baidu\.(?:com|cn))/s/[a-z0-9_\-]{6,40}"
    r"|[（(]\s*(?:小说交流[一二三四五六七八九十\d]{0,4}群|备用[一二三四五六七八九十\d]{0,3}群)[：:\s]{0,4}\d{6,11}\s*[）)]"
    r"|本作品来自互联网及出版图书|全网小说资源[）)]?\s*网盘地址|以上群号搜不到可以加\s*(?:qq|vx|wx|微信)|分享(?:废卢|飞卢)[，,、\s]{0,3}刺猬猫等全网小说"
    # Superscript group-number runs (>=3 superscript digits)
    r"|[²³¹\u2070\u2074-\u2079]{3,}"
    # Hard watermark glyphs: PUA, replacement, invisible/bidi, circled numerals, math alnum, strict rare soup CJK
    r"|[\ue000-\uf8ff\ufffd\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u2460-\u24ff\u2776-\u2793\u3021-\u3029\U0001d400-\U0001d7ff"
    + _STRICT_NON_NAME_SOUP_CLASS
    + r"]+"
    r")",
    re.I,
)

# Secondary boilerplate connectors stripped ONLY after a strong ad/watermark signal is present.
_AD_CONNECTOR_RE = re.compile(
    r"(?:请访问|请浏览|请打开|请点击|请下载|请记住|请关注|请搜索|请刷新|请支持正版"
    r"|访问|浏览|下载|收藏|记住|首发|最新|免费|手机版|整理|制作|分享|收集|校对|全本|看书|小说网|书院|文学网|网址|地址|外群|进群|加群|提醒您"
    r"|(?:百度云|网盘)(?:资源)?搜索(?:资源|神器)?"
    r"|\d{4,20})",
    re.I,
)

# Punctuation/whitespace/bracket glue allowed to remain once ad/watermark atoms are stripped.
_AD_LEFTOVER_PUNCT_RE = re.compile(
    r"^[\s\u3000.,，。、;；:：!！?？\-—–_~·•|/\\()（）\[\]【】《》<>\"'“”‘’「」『』#＃@*+=^`&%$]*$"
)

# Watermark / piracy noise filters so clean-prose recurrence doesn't flag real watermarks.
_WATERMARK_GARBAGE_RE = re.compile(
    r"[\ue000-\uf8ff\ufffd\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u2460-\u24ff\u2776-\u2793\U0001d400-\U0001d7ff]"
    r"|月漪|月椅|笔趣阁|搜书吧|飞卢|顶点小说|飘天文学|零点看书|记住网址|发布页|首发网址|免费外群|\[/?img|https?://|www\.",
    re.I,
)
_WATERMARK_BRAND_TOKENS = frozenset(
    {
        "月漪", "月椅", "首发", "外群", "进群", "加群", "群号", "免费", "网站", "网址",
        "笔趣", "趣阁", "笔趣阁", "搜书", "搜书吧", "飞卢", "顶点", "飘天", "尚香", "零点看书",
        "发布页", "防走丢", "请收藏", "免费阅读", "手机阅读", "手打中", "本章未完", "外群聊",
    }
)
_PIRACY_LATIN_TOKENS = frozenset(
    {
        "yeudusk", "101kks", "ujxsw", "suimeng", "lingdian", "biquge",
        "pan58", "repanso", "xiaoshuotxt", "kziwx",
        "qun", "qq", "vx", "wx",
    }
)
_CJK_DIGIT_ONLY_RE = re.compile(r"^[零〇○一二三四五六七八九十壹貳贰叁叄肆伍陸陆柒捌玖]+$")
_EDGE_STOP_CJK = frozenset(
    "的了是在我有他和她它们这那不也都要就说看到去来着过得地会能把被让给从对为与跟并而但可因所如果又还很最更已刚才却只"
)

# URL sample helper for residual_toxicity (mirrors profile.py NFKC + confusable folding).
_URL_HINT_RE = re.compile(r"[a-zA-Zａ-ｚＡ-Ｚ.．аеорсхіѕһ]")
_DOMAIN_DOT_RE = re.compile(r"(?<=[A-Za-z0-9ａ-ｚＡ-Ｚ０-９])[。．](?=[A-Za-z0-9ａ-ｚＡ-Ｚ０-９])")
_CONFUSABLES = str.maketrans("аеорсхіѕһ", "aeopcxish")
_INVISIBLE_URL_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\u034f\u061c\u180e\u0337]")
_SPACED_URL_RE = re.compile(r"(?:[a-z]\s+){2,}[a-z]|https?\s*:\s*/\s*/", re.I)
_WS_RE = re.compile(r"\s+")
_SITE_ALIAS_RE = re.compile(
    r"yeudusk|101kks|ujxsw|suimeng|m\.lingdian|pan58|repanso|xiaoshuotxt|kziwx", re.I
)
_URL_SAMPLE_RE = re.compile(
    r"https?://|(?<![a-z0-9.-])t\.me/|(?<![a-z0-9+-])[a-z0-9-]{2,}\.(?:com|org|net|cc|la|cn|vip|xyz|top|io|me|tv)(?![a-z0-9])",
    re.I,
)
_TECH_SOCKET_IO_RE = re.compile(r"(?<![a-z0-9.-])socket\.io(?![a-z0-9])", re.I)
_HARMONY_SLOT_RE = re.compile(r"\*{2,}|[〇○]{2}")
_AD_SAMPLE_RE = re.compile(
    r"笔趣阁|搜书吧|顶点小说|飘天文学|尚香书院|飞卢小说网|全本小说网|记住网址|发布页|首发网址|\[img"
    r"|pan\.(?:quark\.cn|baidu\.(?:com|cn))/s/|本作品来自互联网及出版图书|全网小说资源[）)]?\s*网盘地址"
    r"|[（(]\s*(?:小说交流[一二三四五六七八九十\d]{0,4}群|备用[一二三四五六七八九十\d]{0,3}群)[：:\s]{0,4}\d{6,11}\s*[）)]"
    r"|以上群号搜不到可以加\s*(?:qq|vx|wx|微信)|分享(?:废卢|飞卢)[，,、\s]{0,3}刺猬猫等全网小说"
    r"|正在手打中|手打中[!！]{2,}|本章未完(?=[，,！!）)\]】\s]|$)|点击\[?下[一1]页\]?继续阅读",
    re.I,
)
_SOUP_SAMPLE_RE = re.compile(
    r"[\u2460-\u24ff\u2776-\u2793\u3021-\u3029]|加群|进群|外群|群号|[羣峮裠]|(?:扣扣|企鹅)\s*[:：#＃\s]{0,3}[\d\u2460-\u24ff]{3,}"
)

_FULLWIDTH_ASCII_TRANS = str.maketrans(
    {chr(0xFF01 + i): chr(0x21 + i) for i in range(94)}
)
_STRUCTURED_WASH_REPORT_KEYS = frozenset(
    {"schema", "contract_version", "profile", "pre", "post", "stage_timings_ms", "decision_counts"}
)


# ---- Public Dataclasses ----


@dataclass(frozen=True)
class AuditFinding:
    """Single deterministic anomaly finding emitted by the edit-log / residual auditor."""

    book_slug: str
    source_file: str
    category: str
    severity: str
    rule_id: str
    line: int | None
    sample: str
    detail: str

    def __post_init__(self) -> None:
        if self.category not in _VALID_CATEGORIES:
            raise ValueError(f"Invalid audit category: {self.category!r}")
        if self.severity not in _VALID_SEVERITIES:
            raise ValueError(f"Invalid audit severity: {self.severity!r}")
        if self.line is not None and (type(self.line) is bool or not isinstance(self.line, int) or self.line < 0):
            raise ValueError(f"line must be None or a non-negative integer, got {self.line!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AuditFinding":
        return cls(
            book_slug=str(data["book_slug"]),
            source_file=str(data["source_file"]),
            category=str(data["category"]),
            severity=str(data["severity"]),
            rule_id=str(data["rule_id"]),
            line=data.get("line"),
            sample=str(data["sample"]),
            detail=str(data["detail"]),
        )


@dataclass(frozen=True)
class BookAuditSummary:
    """Per-book summary produced by `audit_edit_logs`."""

    book_slug: str
    log_path: str
    report_path: str | None
    reader_path: str | None
    lines_total: int
    approved_edits: int
    review_edits: int
    review_queue_count: int
    edit_rate: float
    incomplete: bool
    report_verdict: str | None
    findings: tuple[AuditFinding, ...]
    top_reasons: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "book_slug": self.book_slug,
            "log_path": self.log_path,
            "report_path": self.report_path,
            "reader_path": self.reader_path,
            "lines_total": self.lines_total,
            "approved_edits": self.approved_edits,
            "review_edits": self.review_edits,
            "review_queue_count": self.review_queue_count,
            "edit_rate": self.edit_rate,
            "incomplete": self.incomplete,
            "report_verdict": self.report_verdict,
            "findings": [f.to_dict() for f in self.findings],
            "top_reasons": dict(self.top_reasons),
        }


@dataclass(frozen=True)
class BatchAuditReport:
    """Batch-level audit report aggregating all scanned edit logs and residual checks."""

    scanned_logs: int
    flagged_books: int
    findings_by_category: dict[str, int]
    findings_by_severity: dict[str, int]
    top_deleted_tokens: list[dict[str, Any]]
    books: tuple[BookAuditSummary, ...]
    anomalies: tuple[AuditFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scanned_logs": self.scanned_logs,
            "flagged_books": self.flagged_books,
            "findings_by_category": dict(self.findings_by_category),
            "findings_by_severity": dict(self.findings_by_severity),
            "top_deleted_tokens": [dict(item) for item in self.top_deleted_tokens],
            "books": [b.to_dict() for b in self.books],
            "anomalies": [a.to_dict() for a in self.anomalies],
        }


# ---- Internal Helpers ----


def _reject_nonfinite_json(value: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {value}")


def _clip_sample(text: str, limit: int = MAX_SAMPLE_CHARS) -> str:
    cleaned = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)] + "..."


def _snippet_around(line: str, start: int, end: int, *, radius: int = 40, limit: int = MAX_SAMPLE_CHARS) -> str:
    if len(line) <= limit:
        return _clip_sample(line, limit)
    lo = max(0, start - radius)
    hi = min(len(line), end + radius)
    if hi - lo > limit - 6:
        hi = lo + max(1, limit - 6)
    prefix = "..." if lo > 0 else ""
    suffix = "..." if hi < len(line) else ""
    return _clip_sample(f"{prefix}{line[lo:hi]}{suffix}", limit)


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    if a_start == a_end:
        return b_start <= a_start < b_end
    if b_start == b_end:
        return a_start <= b_start < a_end
    return a_start < b_end and b_start < a_end


def _safe_nonneg_int(value: Any, default: int = 0) -> int:
    if type(value) is int and value >= 0:
        return value
    return default


def _truncate_utf8(text: str, max_bytes: int) -> str:
    if max_bytes <= 0 or not text:
        return ""
    if len(text.encode("utf-8")) <= max_bytes:
        return text
    out: list[str] = []
    used = 0
    for ch in text:
        ch_len = len(ch.encode("utf-8"))
        if used + ch_len > max_bytes:
            break
        out.append(ch)
        used += ch_len
    return "".join(out)


def _slug_from_log_path(path: Path) -> str:
    name = path.name
    if name.endswith(".edit_log.json"):
        return name[: -len(".edit_log.json")] or "book"
    return path.stem or "book"


def _report_filename_variants(slug: str) -> list[str]:
    if len(slug.encode("utf-8")) > _MAX_REPORT_SLUG_BYTES:
        suffix = "_" + hashlib.sha256(slug.encode("utf-8")).hexdigest()[:16]
        short = _truncate_utf8(slug, _MAX_REPORT_SLUG_BYTES - len(suffix)) + suffix
        return [f"{short}.wash_report.json"]
    return [f"{slug}.wash_report.json"]


def _resolve_sibling(
    log_path: Path,
    explicit_dir: Path | None,
    auto_dir: Path | None,
    subdir_name: str,
    filenames: Sequence[str],
) -> Path | None:
    if explicit_dir is not None:
        search_dirs: list[Path] = [explicit_dir]
    else:
        search_dirs = []
        if auto_dir is not None:
            search_dirs.append(auto_dir)
        if log_path.parent.name == "edit_logs":
            search_dirs.append(log_path.parent.parent / subdir_name)
        search_dirs.append(log_path.parent)
        search_dirs.append(log_path.parent / subdir_name)

    seen: set[Path] = set()
    for d in search_dirs:
        if d in seen:
            continue
        seen.add(d)
        for fname in filenames:
            if len(fname.encode("utf-8")) > _MAX_FILENAME_BYTES:
                continue
            cand = d / fname
            try:
                if cand.is_file():
                    return cand
            except OSError:
                continue
    return None


def _discover_log_paths(
    log_dir_or_paths: Path | Sequence[Path],
) -> tuple[list[Path], Path | None, Path | None]:
    """Return `(log_paths, auto_reader_dir, auto_report_dir)`."""
    auto_reader_dir: Path | None = None
    auto_report_dir: Path | None = None

    if isinstance(log_dir_or_paths, (str, os.PathLike)):
        root = Path(log_dir_or_paths)
        if not root.exists():
            raise FileNotFoundError(f"Edit log path does not exist: {root}")
        if root.is_file():
            return [root], None, None
        sub_logs = root / "edit_logs"
        direct_logs = sorted(root.glob("*.edit_log.json"), key=lambda p: str(p))
        if sub_logs.is_dir():
            sub_found = sorted(sub_logs.glob("*.edit_log.json"), key=lambda p: str(p))
            if sub_found or not direct_logs:
                if (root / "reader").is_dir():
                    auto_reader_dir = root / "reader"
                if (root / "reports").is_dir():
                    auto_report_dir = root / "reports"
                return sub_found, auto_reader_dir, auto_report_dir
        if root.name == "edit_logs":
            if (root.parent / "reader").is_dir():
                auto_reader_dir = root.parent / "reader"
            if (root.parent / "reports").is_dir():
                auto_report_dir = root.parent / "reports"
        return direct_logs, auto_reader_dir, auto_report_dir

    paths = [Path(p) for p in log_dir_or_paths]
    return paths, None, None


def _find_financial_watermark_spans(text: str, *, min_strict: int = 4) -> list[tuple[int, int]]:
    """Find financial-numeral watermark runs in `text`, excluding uppercase Chinese years like 壹玖玖陆年."""
    spans: list[tuple[int, int]] = []
    if not any(ch in _STRICT_FIN_NUMERALS for ch in text):
        return spans
    for m in _FIN_WATERMARK_CAND_RE.finditer(text):
        st, en = m.start(), m.end()
        sub = m.group()
        # Exclude 4-char uppercase Chinese years followed by '年' (e.g. 壹玖玖陆年 / 壹玖玖捌年)
        if len(sub) == 4 and en < len(text) and text[en] == "年" and sub[0] in ("壹", "贰", "貳"):
            continue
        strict_cnt = sum(1 for ch in sub if ch in _STRICT_FIN_NUMERALS)
        if strict_cnt >= min_strict:
            spans.append((st, en))
    return spans


def _fold_ascii_for_ad_check(text: str) -> str:
    """Fold fullwidth ASCII & Cyrillic URL confusables while keeping superscripts/CJK untouched."""
    folded = text.translate(_FULLWIDTH_ASCII_TRANS)
    folded = _DOMAIN_DOT_RE.sub(".", folded)
    return folded.translate(_CONFUSABLES)


def _find_strong_ad_watermark_spans(text: str) -> list[tuple[int, int]]:
    """Return merged spans of unmistakable ad/URL/BBCode/group-soup/financial-run/superscript-run tokens."""
    raw_spans: list[tuple[int, int]] = []
    for candidate in (text, _fold_ascii_for_ad_check(text)):
        for m in _STRONG_AD_WATERMARK_RE.finditer(candidate):
            raw_spans.append((m.start(), m.end()))
    raw_spans.extend(_find_financial_watermark_spans(text, min_strict=4))
    if not raw_spans:
        return []
    raw_spans.sort()
    merged: list[list[int]] = []
    for st, en in raw_spans:
        if not merged or st > merged[-1][1]:
            merged.append([st, en])
        else:
            merged[-1][1] = max(merged[-1][1], en)
    return [(s, e) for s, e in merged]


def _is_pure_ad_or_watermark_text(text: str) -> bool:
    """Return True iff `text` (ignoring whitespace/punctuation) consists purely of recognizable ad/watermark tokens."""
    if not text or not text.strip() or len(text) > 512:
        return False
    strong_spans = _find_strong_ad_watermark_spans(text)
    if not strong_spans:
        return False

    # Remove all strong ad/watermark spans
    parts: list[str] = []
    cursor = 0
    for st, en in strong_spans:
        if st > cursor:
            parts.append(text[cursor:st])
        parts.append(" ")
        cursor = max(cursor, en)
    if cursor < len(text):
        parts.append(text[cursor:])
    residual = "".join(parts)

    # Strip secondary boilerplate connectors only because a strong signal was already confirmed
    residual = _AD_CONNECTOR_RE.sub(" ", residual)
    return bool(_AD_LEFTOVER_PUNCT_RE.fullmatch(residual))


def _is_legitimate_ad_or_watermark_edit(edit: EditOp, orig_line: str | None) -> bool:
    """Unified classifier: True if `edit` deletes purely ad/watermark/URL/group-soup/financial-run content."""
    if not edit.before:
        return False
    if orig_line is not None and 0 <= edit.start < edit.end <= len(orig_line):
        # Never exempt edits overlapping a protected Chinese year (e.g. 壹玖玖捌年)
        y_lo = max(0, edit.start - 8)
        y_hi = min(len(orig_line), edit.end + 8)
        y_win = orig_line[y_lo:y_hi]
        if any(c in y_win for c in "一二壹贰貳"):
            for ym in _CHINESE_YEAR_RE.finditer(y_win):
                if _overlaps(edit.start - y_lo, edit.end - y_lo, ym.start(), ym.end()):
                    return False
    if _is_pure_ad_or_watermark_text(edit.before):
        return True
    if orig_line is not None and 0 <= edit.start < edit.end <= len(orig_line):
        lo = max(0, edit.start - 128)
        hi = min(len(orig_line), edit.end + 128)
        win = orig_line[lo:hi]
        rel_s = edit.start - lo
        rel_e = edit.end - lo
        # Exempt if the deleted span sits strictly inside a single strong ad/URL/BBCode/financial/superscript span
        for a_st, a_en in _find_strong_ad_watermark_spans(win):
            if a_st <= rel_s and rel_e <= a_en:
                return True
    return False


def _is_valid_equation_match(em: re.Match[str]) -> bool:
    lhs = em.group("lhs").strip()
    rhs = em.group("rhs").strip()
    lhs_low = lhs.lower()
    if lhs_low in _BLOCKED_EQ_PREFIXES or lhs_low.endswith("qun") or _PURE_PINYIN_DIGIT_WORD_RE.fullmatch(lhs_low):
        return False
    lhs_tokens = re.findall(r"[A-Za-z]+", lhs)
    if lhs_tokens and (
        all(t.lower() in _BLOCKED_EQ_PREFIXES or t.lower().endswith("qun") for t in lhs_tokens)
        or all(_PURE_PINYIN_DIGIT_WORD_RE.fullmatch(t) for t in lhs_tokens)
    ):
        return False
    rhs_compact = re.sub(r"[-._/\s]+", "", rhs)
    if rhs_compact.isdigit() and len(rhs_compact) >= 6:
        return False
    if rhs_compact.isalpha() and _PURE_PINYIN_DIGIT_WORD_RE.fullmatch(rhs_compact):
        return False
    rhs_alpha = re.sub(r"[-._/\s0-9]+", "", rhs)
    rhs_digits = sum(1 for c in rhs if c.isdigit())
    if rhs_alpha and _PURE_PINYIN_DIGIT_WORD_RE.fullmatch(rhs_alpha) and rhs_digits >= 4:
        return False
    return True


def _is_kaomoji_match(span_text: str) -> bool:
    # Exclude parenthesized URLs/domains or dot/bullet-separated ASCII domains like `(www•biquge•com)`.
    open_pos = span_text.find("(")
    if open_pos < 0:
        open_pos = span_text.find("（")
    close_pos = max(span_text.rfind(")"), span_text.rfind("）"))
    inner = span_text[open_pos + 1 : close_pos] if 0 <= open_pos < close_pos else span_text
    if _KAOMOJI_DOMAIN_INNER_RE.search(inner):
        return False
    if _line_has_folded_url(inner.replace("•", ".").replace("·", ".")):
        return False

    hint_hits = {ch for ch in span_text if ch in _KAOMOJI_HINT_CHARS}
    if hint_hits:
        # If the only kaomoji hint is bullet '•' sitting between ASCII alnums (e.g. `(foo•bar)`), reject.
        if hint_hits == {"•"} and _KAOMOJI_BULLET_BETWEEN_ASCII_RE.search(inner):
            return False
        return True
    if _KAOMOJI_ASCII_FACE_RE.fullmatch(span_text):
        return True
    return False


def _is_heading_like(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if is_chapter_heading(s):
        return True
    if len(s) > 120:
        return False
    m = _CHAPTER_PREFIX_RE.match(s)
    if not m:
        return False
    tail = s[m.end() :]
    if not tail:
        return True
    if _CHAPTER_PROSE_TAIL_RE.match(tail) and s.endswith(("。", "！", "？")):
        return False
    if len(s) > 36 and "，" in tail and s.endswith("。"):
        return False
    return True


def _reconstruct_orig_from_ai_line(ai_line: str, approved_ops: Sequence[EditOp]) -> str | None:
    """Invert approved non-clear EditOps on a 1-to-1 physical `ai.txt` line."""
    ordered = sorted((e for e in approved_ops if e.op != "clear_line"), key=lambda e: (e.start, e.end))
    parts: list[str] = []
    orig_cursor = 0
    ai_cursor = 0
    for op in ordered:
        if op.end - op.start != len(op.before):
            return None
        u_len = op.start - orig_cursor
        if u_len < 0 or ai_cursor + u_len + len(op.after) > len(ai_line):
            return None
        parts.append(ai_line[ai_cursor : ai_cursor + u_len])
        ai_cursor += u_len
        if ai_line[ai_cursor : ai_cursor + len(op.after)] != op.after:
            return None
        parts.append(op.before)
        ai_cursor += len(op.after)
        orig_cursor = op.end
    parts.append(ai_line[ai_cursor:])
    return "".join(parts)


def _load_edit_log_raw(
    log_path: Path,
) -> tuple[dict[str, Any] | None, list[EditOp], dict[int, str], str | None]:
    """Parse an edit log JSON file safely; returns `(data, edits, inline_orig_by_line, error_msg)`."""
    try:
        if log_path.stat().st_size > _MAX_SOURCE_FILE_BYTES:
            return None, [], {}, f"Edit log exceeds size limit ({_MAX_SOURCE_FILE_BYTES} bytes)"
        raw_text = log_path.read_text(encoding="utf-8")
        data = json.loads(raw_text, parse_constant=_reject_nonfinite_json)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return None, [], {}, f"Failed to load edit log JSON: {type(exc).__name__}: {exc}"

    if not isinstance(data, dict):
        return None, [], {}, f"Edit log top-level JSON must be an object, got {type(data).__name__}"
    if not any(k in data for k in ("source_file", "line_count", "edits", "stats")):
        return None, [], {}, "Edit log JSON missing required fields (source_file/line_count/edits/stats)"

    if "source_file" in data and data["source_file"] is not None and not isinstance(data["source_file"], str):
        return None, [], {}, f"Edit log 'source_file' must be a string, got {type(data['source_file']).__name__}"

    if "stats" in data and not isinstance(data["stats"], dict):
        return None, [], {}, f"Edit log 'stats' field must be an object, got {type(data['stats']).__name__}"

    if "proper_nouns" in data and not isinstance(data["proper_nouns"], list):
        return None, [], {}, f"Edit log 'proper_nouns' field must be a list, got {type(data['proper_nouns']).__name__}"

    if "review_queue" in data and not isinstance(data["review_queue"], list):
        return None, [], {}, f"Edit log 'review_queue' field must be a list, got {type(data['review_queue']).__name__}"

    raw_line_count = data.get("line_count", 0)
    if type(raw_line_count) is bool or not isinstance(raw_line_count, int) or raw_line_count < 0:
        return None, [], {}, f"Invalid line_count in edit log: {raw_line_count!r}"

    raw_edits = data.get("edits", [])
    if not isinstance(raw_edits, list):
        return None, [], {}, f"Edit log 'edits' field must be a list, got {type(raw_edits).__name__}"

    edits: list[EditOp] = []
    inline_orig: dict[int, str] = {}
    for idx, item in enumerate(raw_edits):
        if not isinstance(item, dict):
            return None, [], {}, f"Edit entry #{idx} must be an object, got {type(item).__name__}"
        try:
            ln = item["line"]
            op_name = item["op"]
            before = item["before"]
            if not isinstance(op_name, str):
                raise ValueError(f"op must be a string, got {type(op_name).__name__}")
            if not isinstance(before, str):
                raise ValueError(f"before must be a string, got {type(before).__name__}")

            after = item.get("after", "") if "after" in item else ""
            if not isinstance(after, str):
                raise ValueError(f"after must be a string, got {type(after).__name__}")

            tier = item.get("tier", "") if "tier" in item else ""
            if not isinstance(tier, str):
                raise ValueError(f"tier must be a string, got {type(tier).__name__}")

            reason = item.get("reason", "") if "reason" in item else ""
            if not isinstance(reason, str):
                raise ValueError(f"reason must be a string, got {type(reason).__name__}")

            source = item.get("source", "") if "source" in item else ""
            if not isinstance(source, str):
                raise ValueError(f"source must be a string, got {type(source).__name__}")

            status = item.get("status", "approved") if "status" in item else "approved"
            if not isinstance(status, str):
                raise ValueError(f"status must be a string, got {type(status).__name__}")

            st = item.get("start", 0)
            en = item.get("end", st + len(before) if type(st) is int else -1)
            if type(ln) is bool or not isinstance(ln, int) or ln < 1:
                raise ValueError(f"invalid line {ln!r}")
            if type(st) is bool or not isinstance(st, int) or st < 0:
                raise ValueError(f"invalid start {st!r}")
            if type(en) is bool or not isinstance(en, int) or en < st:
                raise ValueError(f"invalid end {en!r}")

            if "confidence" in item:
                conf = item["confidence"]
                if type(conf) is bool or not isinstance(conf, (int, float)) or not math.isfinite(conf):
                    raise ValueError(f"invalid confidence {conf!r}")
                conf_f = float(conf)
            else:
                conf_f = 1.0

            e = EditOp(
                line=ln,
                start=st,
                end=en,
                op=op_name,
                before=before,
                after=after,
                tier=tier,
                reason=reason,
                source=source,
                status=status,
                confidence=conf_f,
            )
        except (KeyError, TypeError, ValueError) as exc:
            return None, [], {}, f"Malformed edit entry #{idx}: {exc}"
        edits.append(e)
        for ctx_key in ("original", "line_text", "context"):
            ctx_val = item.get(ctx_key)
            if isinstance(ctx_val, str) and st <= en <= len(ctx_val) and ctx_val[st:en] == before:
                inline_orig.setdefault(ln, ctx_val)
                break

    raw_rq = data.get("review_queue", [])
    for entry in raw_rq:
        if not isinstance(entry, dict):
            continue
        r_ln = entry.get("line")
        r_orig = entry.get("original")
        if type(r_ln) is int and r_ln >= 1 and isinstance(r_orig, str):
            inline_orig.setdefault(r_ln, r_orig)

    return data, edits, inline_orig, None


def _load_wash_report(
    report_path: Path,
) -> tuple[str | None, tuple[str, ...], bool | None, dict[str, Any] | None, str | None]:
    """Parse sibling wash_report.json safely.

    Returns `(verdict, reasons, incomplete, chapter_health_dict, error_msg)`.
    """
    try:
        if report_path.stat().st_size > _MAX_SOURCE_FILE_BYTES:
            return None, (), None, None, f"Wash report exceeds size limit ({_MAX_SOURCE_FILE_BYTES} bytes)"
        raw = json.loads(report_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite_json)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return None, (), None, None, f"Failed to parse wash report: {type(exc).__name__}: {exc}"
    if not isinstance(raw, dict):
        return None, (), None, None, f"Wash report must be a JSON object, got {type(raw).__name__}"

    is_structured = (
        raw.get("schema") == "wash_report/2"
        or any(k in raw for k in _STRUCTURED_WASH_REPORT_KEYS)
    )

    try:
        wr = WashReport.from_dict(raw)
        ch = wr.chapter_health.to_dict() if wr.chapter_health is not None else None
        return wr.verdict.value, wr.reasons, wr.incomplete, ch, None
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        if is_structured:
            return None, (), None, None, f"Invalid structured wash report: {type(exc).__name__}: {exc}"

    verdict_raw = raw.get("verdict")
    valid_verdicts = {v.value for v in ReportVerdict}
    if not isinstance(verdict_raw, str) or verdict_raw not in valid_verdicts:
        return None, (), None, None, f"Wash report missing valid verdict: {verdict_raw!r}"

    if "reasons" in raw and not isinstance(raw["reasons"], (list, tuple)):
        return None, (), None, None, f"Wash report 'reasons' must be a list, got {type(raw['reasons']).__name__}"
    reasons = tuple(str(r) for r in raw.get("reasons", ()))

    incomplete_raw = raw.get("incomplete")
    if incomplete_raw is not None and type(incomplete_raw) is not bool:
        return None, (), None, None, f"Wash report 'incomplete' must be a boolean, got {type(incomplete_raw).__name__}"

    ch_raw = raw.get("chapter_health")
    if ch_raw is not None and not isinstance(ch_raw, dict):
        return None, (), None, None, f"Wash report 'chapter_health' must be an object, got {type(ch_raw).__name__}"

    return verdict_raw, reasons, incomplete_raw, ch_raw, None


def _line_has_folded_url(line: str) -> bool:
    if not _URL_HINT_RE.search(line):
        return False
    folded = (
        unicodedata.normalize("NFKC", _DOMAIN_DOT_RE.sub(".", line).replace("．", "。"))
        .casefold()
        .translate(_CONFUSABLES)
    )
    compact = _INVISIBLE_URL_RE.sub("", folded)
    if _SPACED_URL_RE.search(compact):
        compact = _WS_RE.sub("", compact)
    if _SITE_ALIAS_RE.search(compact):
        return True
    for candidate in (folded, compact):
        cleaned = candidate if "://" in candidate else _TECH_SOCKET_IO_RE.sub("", candidate)
        if _URL_SAMPLE_RE.search(cleaned):
            return True
    return False


def _find_group_soup_sample(reader_lines: Sequence[str]) -> tuple[int | None, str]:
    """Locate the actual line triggering `profile_book`'s `group_soup` attack."""
    candidates: list[tuple[int, str, str, bool]] = []
    digit_counts: Counter[str] = Counter()

    for idx, line in enumerate(reader_lines, start=1):
        s = line.strip()
        if not s or len(s) > 78:
            continue
        if "|" in s and _inline.TAG_LIST_LINE_RE.match(s):
            continue
        if not _profile._SOUP_HINT_RE.search(s):
            continue
        circled = bool(_triage.CIRCLED_RE.search(s))
        if not (
            circled
            or _profile._DIGIT_RE.search(s)
            or len(_profile._SOUP_HINT_RE.findall(s)) >= 4
            or (len(s) <= 20 and _profile._SOUP_EXTRA_HINT_RE.search(s))
        ):
            continue
        candidate = _soup.analyze_soup_line(idx, _profile._YEAR_RE.sub(" ", line))
        if (
            not candidate.is_hard_protected
            and "ad_banner" not in candidate.signals
            and (candidate.is_high_conf or candidate.is_borderline)
            and len(candidate.decoded_digits) >= 4
        ):
            has_kw = "group_kw" in candidate.signals or bool(_soup._SOUP_CTA_OR_RADIO_RE.search(s))
            candidates.append((idx, line, candidate.decoded_digits, has_kw))
            digit_counts[candidate.decoded_digits] += 1

    if candidates:
        for pred in (
            lambda c: c[3] and digit_counts[c[2]] >= 2,
            lambda c: c[3],
            lambda c: digit_counts[c[2]] >= 2,
            lambda c: True,
        ):
            for idx, line, _digits, _has_kw in candidates:
                if pred((idx, line, _digits, _has_kw)):
                    return idx, _clip_sample(line)

    for idx, line in enumerate(reader_lines, start=1):
        if not line:
            continue
        m = _SOUP_SAMPLE_RE.search(line)
        if m:
            return idx, _snippet_around(line, m.start(), m.end())
    return None, ""


def _find_first_reader_sample(
    reader_lines: Sequence[str],
    predicate_kind: str,
) -> tuple[int | None, str]:
    if predicate_kind == "group_soup":
        return _find_group_soup_sample(reader_lines)
    for idx, line in enumerate(reader_lines, start=1):
        if not line:
            continue
        if predicate_kind in ("pua", "pua_cipher"):
            m = _PUA_RE.search(line)
            if m:
                return idx, _snippet_around(line, m.start(), m.end())
        elif predicate_kind in ("repl", "encoding_corruption"):
            pos = line.find("\ufffd")
            if pos >= 0:
                return idx, _snippet_around(line, pos, pos + 1)
        elif predicate_kind in ("url", "deformed_url"):
            if _line_has_folded_url(line):
                return idx, _clip_sample(line)
        elif predicate_kind == "site_ads":
            m = _AD_SAMPLE_RE.search(line)
            if m:
                return idx, _snippet_around(line, m.start(), m.end())
            if _line_has_folded_url(line):
                return idx, _clip_sample(line)
        elif predicate_kind == "harmony_censored":
            m = _HARMONY_SLOT_RE.search(line)
            if m:
                return idx, _snippet_around(line, m.start(), m.end())
        elif predicate_kind == "yueyi_watermark":
            m = _WATERMARK_GARBAGE_RE.search(line)
            if m:
                return idx, _snippet_around(line, m.start(), m.end())
        elif predicate_kind == "financial_watermark":
            m = _FIN_RUN_3_RE.search(line)
            if m:
                return idx, _snippet_around(line, m.start(), m.end())
    return None, ""


# ---- Per-Edit Detectors ----


def _is_safe_heading_tail_deletion(edit: EditOp, orig_line: str, prefix_end: int) -> bool:
    """Return True iff `edit` strips pure ad/watermark tokens after prefix or pure trailing whitespace."""
    if edit.start < prefix_end:
        return False
    if not edit.before.strip():
        after_tail = orig_line[edit.end :].strip()
        return (
            not after_tail
            or bool(_AD_LEFTOVER_PUNCT_RE.fullmatch(after_tail))
            or _is_pure_ad_or_watermark_text(after_tail)
        )
    return _is_pure_ad_or_watermark_text(edit.before)


def _check_name_or_panel_damage(
    edit: EditOp,
    orig_line: str | None,
    *,
    book_slug: str,
    source_file: str,
) -> AuditFinding | None:
    """Detect deletion/clear_line damage to headings, panels, years, hexagrams, kaomoji, or math."""
    if not edit.before:
        return None
    if edit.op == "sub" and edit.before == edit.after:
        return None

    is_clear = edit.op == "clear_line"
    is_del = edit.op == "del"
    is_harmony_sub = edit.op == "sub" and edit.tier == "harmony"
    if not (is_clear or is_del or is_harmony_sub):
        return None

    # 1. Chapter heading check (del / clear_line)
    if is_clear:
        if _is_heading_like(edit.before):
            return AuditFinding(
                book_slug=book_slug,
                source_file=source_file,
                category="name_or_panel_damage",
                severity="high",
                rule_id="damage_chapter_heading",
                line=edit.line,
                sample=_clip_sample(edit.before),
                detail=f"clear_line wiped chapter heading (reason={edit.reason})",
            )
    elif is_del:
        if orig_line is not None and _is_heading_like(orig_line):
            m_pre = _CHAPTER_PREFIX_RE.match(orig_line)
            prefix_end = m_pre.end() if m_pre is not None else 0
            if _is_safe_heading_tail_deletion(edit, orig_line, prefix_end):
                return None
            return AuditFinding(
                book_slug=book_slug,
                source_file=source_file,
                category="name_or_panel_damage",
                severity="high",
                rule_id="damage_chapter_heading",
                line=edit.line,
                sample=_snippet_around(orig_line, edit.start, edit.end),
                detail=f"Deleted {edit.before!r} inside chapter heading (reason={edit.reason})",
            )
        elif orig_line is None and (_is_heading_like(edit.before) or _CHAPTER_PREFIX_RE.match(edit.before)):
            return AuditFinding(
                book_slug=book_slug,
                source_file=source_file,
                category="name_or_panel_damage",
                severity="high",
                rule_id="damage_chapter_heading",
                line=edit.line,
                sample=_clip_sample(edit.before),
                detail=f"Deleted chapter heading fragment {edit.before!r} (reason={edit.reason})",
            )

    # Exempt purely legitimate ad/watermark/URL/group-soup/financial/superscript deletions.
    if (is_del or is_clear) and _is_legitimate_ad_or_watermark_edit(edit, orig_line):
        return None

    # Build bounded inspection window (<= 320 chars) for O(1) regex work per edit.
    if is_clear:
        line_text = edit.before
        if len(line_text) > 1024:
            windows = [(line_text[:512], 0, 512), (line_text[-512:], 0, 512)]
        else:
            windows = [(line_text, 0, len(line_text))]
    elif orig_line is not None:
        span_len = edit.end - edit.start
        if span_len <= 256:
            lo = max(0, edit.start - 32)
            hi = min(len(orig_line), edit.end + 32)
            windows = [(orig_line[lo:hi], edit.start - lo, edit.end - lo)]
        else:
            lo1 = max(0, edit.start - 32)
            hi1 = min(len(orig_line), edit.start + 160)
            lo2 = max(edit.start, edit.end - 160)
            hi2 = min(len(orig_line), edit.end + 32)
            windows = [
                (orig_line[lo1:hi1], edit.start - lo1, min(edit.end, hi1) - lo1),
                (orig_line[lo2:hi2], max(edit.start, lo2) - lo2, edit.end - lo2),
            ]
    else:
        b = edit.before
        if len(b) > 512:
            windows = [(b[:256], 0, 256), (b[-256:], 0, 256)]
        else:
            windows = [(b, 0, len(b))]

    def _emit(rule_id: str, severity: str, matched: str, win_text: str, rel_s: int, rel_e: int) -> AuditFinding:
        sample_src = _snippet_around(win_text, rel_s, rel_e) if orig_line is not None else _clip_sample(win_text)
        op_desc = "clear_line" if is_clear else f"{edit.op} {edit.before!r}"
        return AuditFinding(
            book_slug=book_slug,
            source_file=source_file,
            category="name_or_panel_damage",
            severity=severity,
            rule_id=rule_id,
            line=edit.line,
            sample=sample_src,
            detail=f"{op_desc} touched protected {rule_id.removeprefix('damage_')} {matched!r} (reason={edit.reason})",
        )

    for win, rel_s, rel_e in windows:
        # 2. Chinese year (checked for del, clear_line, and harmony sub)
        if any(c in win for c in "一二壹贰貳"):
            for m in _CHINESE_YEAR_RE.finditer(win):
                if _overlaps(rel_s, rel_e, m.start(), m.end()):
                    return _emit("damage_chinese_year", "high", m.group(), win, rel_s, rel_e)

        # 3. I-Ching hexagram (checked for del, clear_line, and harmony sub)
        for m in _HEXAGRAM_RE.finditer(win):
            if _overlaps(rel_s, rel_e, m.start(), m.end()):
                return _emit("damage_hexagram", "high", m.group(), win, rel_s, rel_e)

        if is_harmony_sub:
            continue

        # 4. LitRPG panel
        if "面板" in win:
            for m in _LITRPG_PANEL_HEADER_RE.finditer(win):
                if _overlaps(rel_s, rel_e, m.start(), m.end()):
                    return _emit("damage_litrpg_panel", "high", m.group(), win, rel_s, rel_e)
        if any(c.isdigit() for c in win):
            for pat in (_LITRPG_LEVEL_RE, _LITRPG_STAT_BAR_RE, _LITRPG_CJK_STAT_RE):
                for m in pat.finditer(win):
                    if _overlaps(rel_s, rel_e, m.start(), m.end()):
                        return _emit("damage_litrpg_panel", "high", m.group(), win, rel_s, rel_e)

        # 5. Kaomoji (BEFORE math/Greek so Σ(ŎдŎ|||)ﾉﾉ and (￣ω￣=) classify as kaomoji!)
        if "(" in win or "（" in win:
            for m in _KAOMOJI_SPAN_RE.finditer(win):
                if _is_kaomoji_match(m.group()) and _overlaps(rel_s, rel_e, m.start(), m.end()):
                    return _emit("damage_kaomoji", "medium", m.group(), win, rel_s, rel_e)

        # 6. Math equation / exponent / Greek & scientific unit
        if any(c in win for c in "=≈≠≤≥"):
            excluded_eq_spans: list[tuple[int, int]] = []
            if "://" in win or "www." in win.lower() or "t.me/" in win.lower():
                excluded_eq_spans.extend((um.start(), um.end()) for um in _URL_SPAN_RE.finditer(win))
            if "[" in win:
                excluded_eq_spans.extend((bm.start(), bm.end()) for bm in _BBCODE_TAG_RE.finditer(win))
            for m in _EQUATION_RE.finditer(win):
                if (
                    _is_valid_equation_match(m)
                    and _overlaps(rel_s, rel_e, m.start(), m.end())
                    and not any(_overlaps(m.start(), m.end(), es, ee) for es, ee in excluded_eq_spans)
                ):
                    return _emit("damage_math_science", "high", m.group(), win, rel_s, rel_e)
        if "^" in win:
            for m in _MATH_EXPONENT_RE.finditer(win):
                if _overlaps(rel_s, rel_e, m.start(), m.end()):
                    return _emit("damage_math_science", "high", m.group(), win, rel_s, rel_e)
        sup_group_spans = [(sm.start(), sm.end()) for sm in _SUPERSCRIPT_GROUP_RE.finditer(win)]
        for m in _MATH_UNIT_GREEK_RE.finditer(win):
            if _overlaps(rel_s, rel_e, m.start(), m.end()) and not any(
                _overlaps(m.start(), m.end(), ss, se) for ss, se in sup_group_spans
            ):
                return _emit("damage_math_science", "high", m.group(), win, rel_s, rel_e)

    return None


def _extract_overlapping_dict_hits(
    win: str,
    rel_s: int,
    rel_e: int,
    vocab_set: frozenset[str] | set[str],
    lengths: Sequence[int],
) -> str | None:
    """Return the longest word in `vocab_set` overlapping `[rel_s, rel_e)` in `win`."""
    n = len(win)
    for length in lengths:
        if length > n:
            continue
        lo = max(0, rel_s - length + 1)
        hi = min(n - length, rel_e - 1 if rel_e > rel_s else rel_s)
        for pos in range(lo, hi + 1):
            sub = win[pos : pos + length]
            if sub in vocab_set:
                return sub
    return None


def _check_lexicon_collision_static(
    edit: EditOp,
    orig_line: str | None,
    *,
    proper_nouns_set: set[str],
    proper_noun_lengths: tuple[int, ...],
    book_slug: str,
    source_file: str,
) -> tuple[AuditFinding | None, list[tuple[str, bool]]]:
    """Check static lexicon/modern/name/proper-noun collisions for an approved `op="del"` edit.

    Returns `(finding_or_none, clean_prose_candidates)` where each candidate is `(token, is_latin)`
    for deferred book-wide `>= 3` untouched recurrence counting.
    """
    if edit.op != "del" or not edit.before:
        return None, []

    # Common-rule gate: exempt purely legitimate ad/URL/BBCode/promo/group-soup/financial/superscript deletions
    # across ALL lexicon collision checks (Steps 1-4).
    if _is_legitimate_ad_or_watermark_edit(edit, orig_line):
        return None, []

    if orig_line is not None:
        span_len = edit.end - edit.start
        if span_len > 256:
            lo1 = max(0, edit.start - 24)
            hi1 = min(len(orig_line), edit.start + 160)
            lo2 = max(edit.start, edit.end - 160)
            hi2 = min(len(orig_line), edit.end + 24)
            windows = [
                (orig_line[lo1:hi1], edit.start - lo1, min(edit.end, hi1) - lo1),
                (orig_line[lo2:hi2], max(edit.start, lo2) - lo2, edit.end - lo2),
            ]
        else:
            lo = max(0, edit.start - 24)
            hi = min(len(orig_line), edit.end + 24)
            windows = [(orig_line[lo:hi], edit.start - lo, edit.end - lo)]
    else:
        b = edit.before
        if len(b) > 256:
            windows = [(b[:160], 0, 160), (b[-160:], 0, 160)]
        else:
            windows = [(b, 0, len(b))]

    before_label = _clip_sample(edit.before, 48)

    for win, rel_s, rel_e in windows:
        sample = _snippet_around(win, rel_s, rel_e) if orig_line is not None else _clip_sample(win)

        # 1. Book-specific mined `proper_nouns` collision
        if proper_nouns_set:
            hit_noun = _extract_overlapping_dict_hits(win, rel_s, rel_e, proper_nouns_set, proper_noun_lengths)
            if hit_noun is not None:
                return (
                    AuditFinding(
                        book_slug=book_slug,
                        source_file=source_file,
                        category="lexicon_collision",
                        severity="high",
                        rule_id="lexicon_proper_noun_collision",
                        line=edit.line,
                        sample=sample,
                        detail=f"Deleted {before_label!r} collided with book proper noun {hit_noun!r} (reason={edit.reason})",
                    ),
                    [],
                )

        # 2. Protected CJK names (surname+numeral, title+numeral, X月怡) & curated idioms/words
        fin_runs = _find_financial_watermark_spans(win, min_strict=3)
        for m in _YUEYI_NAME_RE.finditer(win):
            if _overlaps(rel_s, rel_e, m.start(), m.end()):
                return (
                    AuditFinding(
                        book_slug=book_slug,
                        source_file=source_file,
                        category="lexicon_collision",
                        severity="high",
                        rule_id="lexicon_cjk_name_or_idiom",
                        line=edit.line,
                        sample=sample,
                        detail=f"Deleted {before_label!r} collided with protected name {m.group()!r} (reason={edit.reason})",
                    ),
                    [],
                )
        for m in _TITLE_FIN_NAME_RE.finditer(win):
            if _overlaps(rel_s, rel_e, m.start(), m.end()) and not any(
                _overlaps(m.start(), m.end(), fs, fe) for fs, fe in fin_runs
            ):
                return (
                    AuditFinding(
                        book_slug=book_slug,
                        source_file=source_file,
                        category="lexicon_collision",
                        severity="high",
                        rule_id="lexicon_cjk_name_or_idiom",
                        line=edit.line,
                        sample=sample,
                        detail=f"Deleted {before_label!r} collided with protected title/name {m.group()!r} (reason={edit.reason})",
                    ),
                    [],
                )
        for m in _SURNAME_FIN_NAME_RE.finditer(win):
            if _overlaps(rel_s, rel_e, m.start(), m.end()) and not any(
                _overlaps(m.start(), m.end(), fs, fe) for fs, fe in fin_runs
            ):
                return (
                    AuditFinding(
                        book_slug=book_slug,
                        source_file=source_file,
                        category="lexicon_collision",
                        severity="high",
                        rule_id="lexicon_cjk_name_or_idiom",
                        line=edit.line,
                        sample=sample,
                        detail=f"Deleted {before_label!r} collided with protected name {m.group()!r} (reason={edit.reason})",
                    ),
                    [],
                )

        hit_lex = _extract_overlapping_dict_hits(
            win, rel_s, rel_e, _PROTECTED_LEXICON_WORDS, _PROTECTED_LEXICON_LENGTHS
        )
        if hit_lex is not None and not any(
            _overlaps(rel_s, rel_e, fs, fe) for fs, fe in fin_runs
        ):
            return (
                AuditFinding(
                    book_slug=book_slug,
                    source_file=source_file,
                    category="lexicon_collision",
                    severity="high",
                    rule_id="lexicon_cjk_name_or_idiom",
                    line=edit.line,
                    sample=sample,
                    detail=f"Deleted {before_label!r} collided with protected lexicon word {hit_lex!r} (reason={edit.reason})",
                ),
                [],
            )

        # 3. Modern CJK-Latin / acronym / tech domain tokens (C语言, U盘, T病毒, B超, A级, CPU, WiFi, socket.io, node.js, asp.net...)
        for m in _MODERN_LEXICON_RE.finditer(win):
            if _overlaps(rel_s, rel_e, m.start(), m.end()):
                return (
                    AuditFinding(
                        book_slug=book_slug,
                        source_file=source_file,
                        category="lexicon_collision",
                        severity="high",
                        rule_id="lexicon_modern_token",
                        line=edit.line,
                        sample=sample,
                        detail=f"Deleted {before_label!r} collided with modern/tech token {m.group()!r} (reason={edit.reason})",
                    ),
                    [],
                )

    win, rel_s, rel_e = windows[0]

    # 4. Collect candidate surrounding 2-4 char CJK / Latin words for book-wide >= 3 untouched check
    if _WATERMARK_GARBAGE_RE.search(edit.before):
        return None, []
    stripped_before = edit.before.strip()
    if not stripped_before or len(stripped_before) > 16:
        return None, []

    candidates: list[tuple[str, bool]] = []
    seen_cands: set[str] = set()

    # CJK 2-4 char surrounding words within the same CJK run
    for rm in _CJK_RUN_RE.finditer(win):
        r_st, r_en = rm.start(), rm.end()
        if not _overlaps(rel_s, rel_e, r_st, r_en):
            continue
        run = rm.group()
        if len(run) < 2:
            continue
        ov_lo = max(rel_s, r_st) - r_st
        ov_hi = min(rel_e, r_en) - r_st
        for length in (4, 3, 2):
            if len(run) < length:
                continue
            p_lo = max(0, ov_lo - length + 1)
            p_hi = min(len(run) - length, ov_hi - 1 if ov_hi > ov_lo else ov_lo)
            for pos in range(p_lo, p_hi + 1):
                gram = run[pos : pos + length]
                if gram in seen_cands or gram in _WATERMARK_BRAND_TOKENS:
                    continue
                if any(ch in _STRICT_NON_NAME_SOUP_CJK for ch in gram):
                    continue
                if _CJK_DIGIT_ONLY_RE.fullmatch(gram):
                    continue
                # Avoid spurious 2-char stop-particle bigrams like "他一" / "了三"
                if length == 2 and (gram[0] in _EDGE_STOP_CJK or gram[-1] in _EDGE_STOP_CJK):
                    continue
                if length >= 3 and (gram[0] in _EDGE_STOP_CJK and gram[-1] in _EDGE_STOP_CJK):
                    continue
                seen_cands.add(gram)
                candidates.append((gram, False))

    # Contiguous Latin words overlapping `[rel_s, rel_e)`
    for lm in _LATIN_WORD_RE.finditer(win):
        if not _overlaps(rel_s, rel_e, lm.start(), lm.end()):
            continue
        tok = lm.group()
        low = tok.lower()
        if tok in seen_cands or len(tok) < 2:
            continue
        if sum(1 for c in tok if c.isalpha()) < 2:
            continue
        if low in _PIRACY_LATIN_TOKENS or _PURE_PINYIN_DIGIT_WORD_RE.fullmatch(low):
            continue
        seen_cands.add(tok)
        candidates.append((tok, True))

    return None, candidates


def _count_clean_prose_tokens(
    clean_lines: Sequence[str],
    cjk_tokens: Sequence[str],
    latin_tokens: Sequence[str],
) -> dict[str, int]:
    """Count untouched occurrences of candidate CJK and Latin tokens across clean lines in O(N)."""
    counts: dict[str, int] = {}
    if not clean_lines or (not cjk_tokens and not latin_tokens):
        return counts

    if cjk_tokens:
        joined = "\n".join(clean_lines)
        for tok in cjk_tokens[:_MAX_CLEAN_PROSE_CANDIDATES]:
            counts[tok] = joined.count(tok)

    if latin_tokens:
        target_latin = set(latin_tokens[:_MAX_CLEAN_PROSE_CANDIDATES])
        latin_counter: Counter[str] = Counter()
        for line in clean_lines:
            if not any("A" <= c <= "Z" or "a" <= c <= "z" for c in line):
                continue
            for m in _LATIN_WORD_RE.finditer(line):
                w = m.group()
                if w in target_latin:
                    latin_counter[w] += 1
        for tok in target_latin:
            counts[tok] = latin_counter.get(tok, 0)

    return counts


# ---- Book-Level Audit Orchestration ----


def _audit_single_book(
    log_path: Path,
    *,
    explicit_reader_dir: Path | None,
    explicit_report_dir: Path | None,
    auto_reader_dir: Path | None,
    auto_report_dir: Path | None,
    scan_readers: bool,
    max_findings_per_book: int,
    batch_del_counts: Counter[str],
    batch_del_books: Counter[str],
) -> tuple[dict[str, Any], list[AuditFinding]]:
    """Audit one edit log and its optional sibling report/reader files."""
    slug = _slug_from_log_path(log_path)
    report_path = _resolve_sibling(
        log_path, explicit_report_dir, auto_report_dir, "reports", _report_filename_variants(slug)
    )
    reader_path = _resolve_sibling(
        log_path, explicit_reader_dir, auto_reader_dir, "reader", (f"{slug}.reader.txt",)
    )
    ai_path = _resolve_sibling(log_path, None, None, "ai", (f"{slug}.ai.txt",))

    data, edits, inline_orig, load_err = _load_edit_log_raw(log_path)
    if load_err is not None or data is None:
        finding = AuditFinding(
            book_slug=slug,
            source_file=str(log_path),
            category="density_outlier",
            severity="high",
            rule_id="corrupt_edit_log",
            line=None,
            sample=_clip_sample(log_path.name),
            detail=load_err or "Corrupt edit log JSON",
        )
        meta = {
            "valid": False,
            "book_slug": slug,
            "source_file": str(log_path),
            "log_path": str(log_path),
            "report_path": str(report_path) if report_path else None,
            "reader_path": str(reader_path) if reader_path else None,
            "lines_total": 0,
            "approved_edits": 0,
            "review_edits": 0,
            "review_queue_count": 0,
            "edit_rate": 0.0,
            "incomplete": False,
            "report_verdict": None,
            "top_reasons": {},
        }
        return meta, [finding]

    source_file = str(data.get("source_file") or log_path)
    stats = data.get("stats") if isinstance(data.get("stats"), dict) else {}
    llm_stats = stats.get("llm_stats") if isinstance(stats.get("llm_stats"), dict) else {}
    raw_proper_nouns = data.get("proper_nouns") if isinstance(data.get("proper_nouns"), list) else []
    proper_nouns_set = {
        str(n).strip() for n in raw_proper_nouns if isinstance(n, str) and 2 <= len(n.strip()) <= 16
    }
    proper_noun_lengths = tuple(sorted({len(n) for n in proper_nouns_set}, reverse=True))

    line_count = _safe_nonneg_int(data.get("line_count", 0))
    lines_total = _safe_nonneg_int(stats.get("lines_total"), line_count) or line_count

    approved_from_list = sum(1 for e in edits if e.status == "approved")
    review_from_list = sum(1 for e in edits if e.status == "review")
    approved_edits = max(approved_from_list, _safe_nonneg_int(stats.get("total_approved_edits")))
    review_edits = max(review_from_list, _safe_nonneg_int(stats.get("total_review_edits")))
    raw_rq = data.get("review_queue")
    rq_from_list = len(raw_rq) if isinstance(raw_rq, list) else 0
    review_queue_count = max(rq_from_list, _safe_nonneg_int(stats.get("review_queue_count")))
    edit_rate = round(approved_edits / max(1, lines_total), 6)

    # Top reasons & batch-wide deleted token stats
    reason_counter: Counter[str] = Counter()
    book_del_tokens: set[str] = set()
    for e in edits:
        if e.reason:
            reason_counter[e.reason] += 1
        if e.status == "approved" and e.op == "del" and e.before:
            tok = e.before if len(e.before) <= 80 else e.before[:77] + "..."
            batch_del_counts[tok] += 1
            book_del_tokens.add(tok)
    for tok in book_del_tokens:
        batch_del_books[tok] += 1

    top_reasons = dict(
        sorted(reason_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:_TOP_REASONS_LIMIT]
    )

    findings: list[AuditFinding] = []

    # ---- Sibling wash_report.json ----
    report_verdict: str | None = None
    report_incomplete: bool | None = None
    report_ch: dict[str, Any] | None = None
    if report_path is not None:
        rv, r_reasons, r_inc, r_ch, r_err = _load_wash_report(report_path)
        if r_err is not None:
            findings.append(
                AuditFinding(
                    book_slug=slug,
                    source_file=source_file,
                    category="density_outlier",
                    severity="medium",
                    rule_id="corrupt_wash_report",
                    line=None,
                    sample=_clip_sample(report_path.name),
                    detail=r_err,
                )
            )
        else:
            report_verdict = rv
            report_incomplete = r_inc
            report_ch = r_ch
            if report_verdict in (ReportVerdict.FAIL.value, ReportVerdict.QUARANTINE.value):
                findings.append(
                    AuditFinding(
                        book_slug=slug,
                        source_file=source_file,
                        category="density_outlier",
                        severity="high",
                        rule_id=f"wash_report_{report_verdict}",
                        line=None,
                        sample=_clip_sample(", ".join(r_reasons) if r_reasons else report_verdict),
                        detail=f"Sibling wash_report.json has verdict={report_verdict!r} (reasons={list(r_reasons)})",
                    )
                )

    incomplete = bool(llm_stats.get("incomplete", False)) or bool(report_incomplete)

    # ---- Book-level density_outlier signals ----
    if approved_edits >= 20 and edit_rate >= 0.15:
        findings.append(
            AuditFinding(
                book_slug=slug,
                source_file=source_file,
                category="density_outlier",
                severity="high" if edit_rate >= 0.25 else "medium",
                rule_id="high_edit_rate",
                line=None,
                sample=f"edit_rate={edit_rate:.4f} ({approved_edits}/{max(1, lines_total)})",
                detail=f"Approved edit rate {edit_rate:.4f} >= 0.15 threshold ({approved_edits} edits across {lines_total} lines)",
            )
        )

    clean_safe_mode = llm_stats.get("clean_safe_mode")
    total_review = review_edits + review_queue_count
    review_denom = approved_edits + total_review
    if clean_safe_mode is False and total_review >= 5 and review_denom > 0:
        review_ratio = total_review / review_denom
        if review_ratio >= 0.25:
            findings.append(
                AuditFinding(
                    book_slug=slug,
                    source_file=source_file,
                    category="density_outlier",
                    severity="medium",
                    rule_id="high_review_ratio",
                    line=None,
                    sample=f"review_ratio={review_ratio:.3f} ({total_review}/{review_denom})",
                    detail=f"clean_safe_mode=False with high review ratio {review_ratio:.3f} (review_edits={review_edits}, review_queue={review_queue_count})",
                )
            )

    if incomplete:
        findings.append(
            AuditFinding(
                book_slug=slug,
                source_file=source_file,
                category="density_outlier",
                severity="high",
                rule_id="incomplete_wash",
                line=None,
                sample=f"incomplete=True ({slug})",
                detail="Book wash marked incomplete (unresolved LLM/harmony/PUA batches)",
            )
        )

    pua_llm_failures = _safe_nonneg_int(llm_stats.get("pua_llm_failures"))
    if pua_llm_failures > 0:
        findings.append(
            AuditFinding(
                book_slug=slug,
                source_file=source_file,
                category="density_outlier",
                severity="high",
                rule_id="pua_llm_failures",
                line=None,
                sample=f"pua_llm_failures={pua_llm_failures}",
                detail=f"PUA solver encountered {pua_llm_failures} LLM failure(s)",
            )
        )

    harmony_failed_batches = _safe_nonneg_int(llm_stats.get("harmony_failed_batches"))
    harmony_llm_failures = _safe_nonneg_int(llm_stats.get("harmony_llm_failures"))
    if harmony_failed_batches > 0 or harmony_llm_failures > 0:
        findings.append(
            AuditFinding(
                book_slug=slug,
                source_file=source_file,
                category="density_outlier",
                severity="high" if harmony_failed_batches > 0 else "medium",
                rule_id="harmony_failed_batches",
                line=None,
                sample=f"harmony_failed_batches={harmony_failed_batches}, harmony_llm_failures={harmony_llm_failures}",
                detail=f"Harmony restoration had failed_batches={harmony_failed_batches}, llm_failures={harmony_llm_failures}",
            )
        )

    # ---- Load optional text context for line-level and residual audits ----
    approved_edits_list = [e for e in edits if e.status == "approved"]
    needs_line_context = any(e.op == "del" or (e.op == "sub" and e.tier == "harmony") for e in approved_edits_list)

    ai_lines: list[str] | None = None
    source_lines: list[str] | None = None
    reader_lines: list[str] | None = None

    if scan_readers and reader_path is not None:
        try:
            reader_size = reader_path.stat().st_size
            if reader_size > _MAX_SOURCE_FILE_BYTES:
                findings.append(
                    AuditFinding(
                        book_slug=slug,
                        source_file=source_file,
                        category="density_outlier",
                        severity="medium",
                        rule_id="unreadable_reader_file",
                        line=None,
                        sample=_clip_sample(reader_path.name),
                        detail=f"Reader file exceeds size cap ({reader_size} > {_MAX_SOURCE_FILE_BYTES} bytes)",
                    )
                )
            else:
                reader_text = reader_path.read_text(encoding="utf-8", errors="replace")
                reader_lines = split_physical_lines(reader_text)
        except OSError as exc:
            findings.append(
                AuditFinding(
                    book_slug=slug,
                    source_file=source_file,
                    category="density_outlier",
                    severity="medium",
                    rule_id="unreadable_reader_file",
                    line=None,
                    sample=_clip_sample(reader_path.name),
                    detail=f"Failed to read reader file: {type(exc).__name__}: {exc}",
                )
            )
            reader_lines = None

    if needs_line_context:
        if ai_path is not None:
            try:
                if ai_path.stat().st_size <= _MAX_SOURCE_FILE_BYTES:
                    ai_lines = split_physical_lines(ai_path.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                ai_lines = None
        if ai_lines is None:
            raw_source_file = data.get("source_file")
            if isinstance(raw_source_file, str) and raw_source_file.strip():
                src_candidate = Path(raw_source_file)
                try:
                    if (
                        src_candidate.is_file()
                        and src_candidate.resolve() != log_path.resolve()
                        and src_candidate.stat().st_size <= _MAX_SOURCE_FILE_BYTES
                    ):
                        source_lines = read_novel_file(src_candidate).lines
                except (OSError, ValueError, UnicodeError):
                    source_lines = None

    approved_by_line: dict[int, list[EditOp]] = {}
    for e in approved_edits_list:
        approved_by_line.setdefault(e.line, []).append(e)

    # Conservative aligned reader fallback when both ai.txt and source_file are absent
    # and no line count / heading shift occurred.
    reader_line_aligned = (
        ai_lines is None
        and source_lines is None
        and reader_lines is not None
        and lines_total > 0
        and len(reader_lines) == lines_total
        and _safe_nonneg_int(stats.get("soup_cleared_lines")) == 0
        and not any(e.op == "clear_line" for e in approved_edits_list)
        and not any(is_chapter_heading(l) for l in reader_lines)
    )

    orig_line_cache: dict[int, str | None] = {}

    def _get_orig_line(edit: EditOp) -> str | None:
        if edit.op == "clear_line":
            return edit.before
        ln = edit.line
        if ln in orig_line_cache:
            cand = orig_line_cache[ln]
        else:
            cand = inline_orig.get(ln)
            if cand is None and ai_lines is not None and 1 <= ln <= len(ai_lines):
                cand = _reconstruct_orig_from_ai_line(ai_lines[ln - 1], approved_by_line.get(ln, ()))
            if cand is None and source_lines is not None and 1 <= ln <= len(source_lines):
                cand = source_lines[ln - 1]
            if cand is None and reader_line_aligned and reader_lines is not None and 1 <= ln <= len(reader_lines):
                cand = _reconstruct_orig_from_ai_line(reader_lines[ln - 1], approved_by_line.get(ln, ()))
            orig_line_cache[ln] = cand
        if cand is not None and 0 <= edit.start <= edit.end <= len(cand) and cand[edit.start : edit.end] == edit.before:
            return cand
        return None

    # ---- Per-edit checks: name_or_panel_damage & lexicon_collision ----
    deferred_prose_checks: list[tuple[EditOp, str | None, list[tuple[str, bool]]]] = []
    cjk_cand_tokens: list[str] = []
    latin_cand_tokens: list[str] = []
    seen_cjk_cands: set[str] = set()
    seen_latin_cands: set[str] = set()
    per_cat_limit = max(max_findings_per_book * 4, 200)
    dmg_hits = 0
    lex_hits = 0

    for e in approved_edits_list:
        if dmg_hits >= per_cat_limit and lex_hits >= per_cat_limit:
            break
        orig_line = _get_orig_line(e)
        if dmg_hits < per_cat_limit:
            dmg = _check_name_or_panel_damage(e, orig_line, book_slug=slug, source_file=source_file)
            if dmg is not None:
                findings.append(dmg)
                dmg_hits += 1
                # Avoid redundant lexicon_modern_token double-alert on LitRPG stats like HP/Lv.5.
                if dmg.rule_id in ("damage_litrpg_panel", "damage_kaomoji", "damage_math_science"):
                    continue

        if e.op == "del" and lex_hits < per_cat_limit:
            lex_finding, cands = _check_lexicon_collision_static(
                e,
                orig_line,
                proper_nouns_set=proper_nouns_set,
                proper_noun_lengths=proper_noun_lengths,
                book_slug=slug,
                source_file=source_file,
            )
            if lex_finding is not None:
                findings.append(lex_finding)
                lex_hits += 1
            elif cands and len(deferred_prose_checks) < per_cat_limit:
                deferred_prose_checks.append((e, orig_line, cands))
                for tok, is_lat in cands:
                    if is_lat:
                        if tok not in seen_latin_cands and len(latin_cand_tokens) < _MAX_CLEAN_PROSE_CANDIDATES:
                            seen_latin_cands.add(tok)
                            latin_cand_tokens.append(tok)
                    else:
                        if tok not in seen_cjk_cands and len(cjk_cand_tokens) < _MAX_CLEAN_PROSE_CANDIDATES:
                            seen_cjk_cands.add(tok)
                            cjk_cand_tokens.append(tok)

    # Deferred book-wide >= 3 untouched clean-prose collision check
    if deferred_prose_checks and (cjk_cand_tokens or latin_cand_tokens):
        clean_lines: list[str] = []
        if reader_lines is not None:
            clean_lines = reader_lines
        elif source_lines is not None:
            clean_lines = [l for i, l in enumerate(source_lines, start=1) if i not in approved_by_line]
        elif ai_lines is not None:
            clean_lines = [l for i, l in enumerate(ai_lines, start=1) if i not in approved_by_line]

        if clean_lines:
            token_counts = _count_clean_prose_tokens(clean_lines, cjk_cand_tokens, latin_cand_tokens)
            for e, orig_line, cands in deferred_prose_checks:
                best_tok: str | None = None
                best_cnt = 0
                for tok, _is_lat in cands:
                    cnt = token_counts.get(tok, 0)
                    if cnt >= 3 and (cnt > best_cnt or (cnt == best_cnt and best_tok is not None and len(tok) > len(best_tok))):
                        best_tok = tok
                        best_cnt = cnt
                if best_tok is not None:
                    sample = (
                        _snippet_around(orig_line, e.start, e.end)
                        if orig_line is not None
                        else _clip_sample(e.before)
                    )
                    findings.append(
                        AuditFinding(
                            book_slug=slug,
                            source_file=source_file,
                            category="lexicon_collision",
                            severity="high" if best_cnt >= 5 else "medium",
                            rule_id="lexicon_clean_prose_collision",
                            line=e.line,
                            sample=sample,
                            detail=(
                                f"Deleted {e.before!r} inside recurring clean prose word {best_tok!r} "
                                f"(appears {best_cnt}x untouched in book; reason={e.reason})"
                            ),
                        )
                    )

    # ---- Residual toxicity audit on washed reader.txt ----
    if scan_readers and reader_lines is not None:
        prof: BookProfile = profile_book(reader_lines)
        feats = prof.features if prof.features else extract_features(reader_lines)
        pua_count = int(feats.get("pua_count", 0.0))
        repl_count = int(feats.get("repl_count", 0.0))
        url_lines = int(feats.get("url_lines", 0.0))

        if pua_count > 0:
            ln, smp = _find_first_reader_sample(reader_lines, "pua")
            findings.append(
                AuditFinding(
                    book_slug=slug,
                    source_file=source_file,
                    category="residual_toxicity",
                    severity="high",
                    rule_id="residual_pua",
                    line=ln,
                    sample=smp or f"pua_count={pua_count}",
                    detail=f"Washed reader edition still contains {pua_count} PUA character(s)",
                )
            )

        if repl_count > 0:
            ln, smp = _find_first_reader_sample(reader_lines, "repl")
            findings.append(
                AuditFinding(
                    book_slug=slug,
                    source_file=source_file,
                    category="residual_toxicity",
                    severity="high",
                    rule_id="residual_replacement_char",
                    line=ln,
                    sample=smp or f"repl_count={repl_count}",
                    detail=f"Washed reader edition still contains {repl_count} U+FFFD replacement character(s)",
                )
            )

        for attack_key in sorted(prof.attacks):
            if not prof.is_attack_confirmed(attack_key):
                continue
            ev_summary = ", ".join(f"{ev.key}={ev.value}" for ev in prof.attacks[attack_key])
            ln, smp = _find_first_reader_sample(reader_lines, attack_key)
            findings.append(
                AuditFinding(
                    book_slug=slug,
                    source_file=source_file,
                    category="residual_toxicity",
                    severity="high",
                    rule_id=f"residual_attack_{attack_key}",
                    line=ln,
                    sample=smp or _clip_sample(f"{attack_key}: {ev_summary}"),
                    detail=f"Confirmed residual attack {attack_key!r} on washed reader ({ev_summary})",
                )
            )

        if url_lines >= 3:
            ln, smp = _find_first_reader_sample(reader_lines, "url")
            findings.append(
                AuditFinding(
                    book_slug=slug,
                    source_file=source_file,
                    category="residual_toxicity",
                    severity="high" if url_lines >= 10 else "medium",
                    rule_id="residual_url_lines",
                    line=ln,
                    sample=smp or f"url_lines={url_lines}",
                    detail=f"Washed reader edition still has {url_lines} URL/piracy-domain line(s)",
                )
            )

    # ---- Chapter health defects (from wash_report or edit_log.stats.chapter_health) ----
    ch_data = report_ch if report_ch is not None else (
        stats.get("chapter_health") if isinstance(stats.get("chapter_health"), dict) else None
    )
    if ch_data is not None:
        try:
            ch_summary = ChapterHealthSummary.from_dict(ch_data)
            chapters_scanned = ch_summary.chapters_scanned
            stubs = ch_summary.stub_chapters
            truncated = ch_summary.truncated_chapters
            splices = ch_summary.splice_suspect_chapters
        except (KeyError, TypeError, ValueError):
            chapters_scanned = _safe_nonneg_int(ch_data.get("chapters_scanned"))
            stubs = tuple(ch_data.get("stub_chapters", ())) if isinstance(ch_data.get("stub_chapters"), (list, tuple)) else ()
            truncated = tuple(ch_data.get("truncated_chapters", ())) if isinstance(ch_data.get("truncated_chapters"), (list, tuple)) else ()
            splices = tuple(ch_data.get("splice_suspect_chapters", ())) if isinstance(ch_data.get("splice_suspect_chapters"), (list, tuple)) else ()

        if stubs:
            severe_stub = len(stubs) >= 3 and len(stubs) * 2 >= max(1, chapters_scanned)
            findings.append(
                AuditFinding(
                    book_slug=slug,
                    source_file=source_file,
                    category="residual_toxicity",
                    severity="high" if severe_stub else "medium",
                    rule_id="chapter_health_stub",
                    line=None,
                    sample=_clip_sample(f"stub_chapters={list(stubs[:12])}"),
                    detail=f"Chapter health reported {len(stubs)} stub chapter(s) out of {chapters_scanned} scanned",
                )
            )
        if truncated:
            findings.append(
                AuditFinding(
                    book_slug=slug,
                    source_file=source_file,
                    category="residual_toxicity",
                    severity="medium",
                    rule_id="chapter_health_truncated",
                    line=None,
                    sample=_clip_sample(f"truncated_chapters={list(truncated[:12])}"),
                    detail=f"Chapter health reported {len(truncated)} truncated chapter(s) out of {chapters_scanned} scanned",
                )
            )
        if splices:
            findings.append(
                AuditFinding(
                    book_slug=slug,
                    source_file=source_file,
                    category="residual_toxicity",
                    severity="high" if len(splices) >= 2 else "medium",
                    rule_id="chapter_health_splice",
                    line=None,
                    sample=_clip_sample(f"splice_suspect_chapters={list(splices[:12])}"),
                    detail=f"Chapter health reported {len(splices)} splice-suspect chapter(s) out of {chapters_scanned} scanned",
                )
            )

    meta = {
        "valid": True,
        "book_slug": slug,
        "source_file": source_file,
        "log_path": str(log_path),
        "report_path": str(report_path) if report_path else None,
        "reader_path": str(reader_path) if reader_path else None,
        "lines_total": lines_total,
        "approved_edits": approved_edits,
        "review_edits": review_edits,
        "review_queue_count": review_queue_count,
        "edit_rate": edit_rate,
        "incomplete": incomplete,
        "report_verdict": report_verdict,
        "top_reasons": top_reasons,
    }
    return meta, findings


# ---- Public API Functions ----


def audit_edit_logs(
    log_dir_or_paths: Path | Sequence[Path],
    *,
    reader_dir: Path | None = None,
    report_dir: Path | None = None,
    scan_readers: bool = True,
    max_findings_per_book: int = 50,
) -> BatchAuditReport:
    """Audit one or more `*.edit_log.json` files (plus optional sibling reports and reader files)."""
    if type(max_findings_per_book) is bool or not isinstance(max_findings_per_book, int) or max_findings_per_book < 0:
        raise ValueError(f"max_findings_per_book must be a non-negative integer, got {max_findings_per_book!r}")

    explicit_reader_dir = Path(reader_dir) if reader_dir is not None else None
    explicit_report_dir = Path(report_dir) if report_dir is not None else None
    log_paths, auto_reader_dir, auto_report_dir = _discover_log_paths(log_dir_or_paths)

    batch_del_counts: Counter[str] = Counter()
    batch_del_books: Counter[str] = Counter()
    staged: list[tuple[dict[str, Any], list[AuditFinding]]] = []

    for lp in log_paths:
        staged.append(
            _audit_single_book(
                lp,
                explicit_reader_dir=explicit_reader_dir,
                explicit_report_dir=explicit_report_dir,
                auto_reader_dir=auto_reader_dir,
                auto_report_dir=auto_report_dir,
                scan_readers=scan_readers,
                max_findings_per_book=max_findings_per_book,
                batch_del_counts=batch_del_counts,
                batch_del_books=batch_del_books,
            )
        )

    # Batch-level statistical outlier detection (Tukey median + 3 * IQR across >= 5 valid books, with rate floor)
    valid_rates = [meta["edit_rate"] for meta, _ in staged if meta["valid"]]
    if len(valid_rates) >= 5:
        q1, med, q3 = statistics.quantiles(valid_rates, n=4, method="inclusive")
        iqr = q3 - q1
        threshold = max(med + 3.0 * iqr, _MIN_BATCH_OUTLIER_RATE)
        for meta, book_findings in staged:
            if not meta["valid"]:
                continue
            if meta["approved_edits"] >= 20 and meta["edit_rate"] > threshold:
                if not any(f.rule_id == "high_edit_rate" for f in book_findings):
                    book_findings.append(
                        AuditFinding(
                            book_slug=meta["book_slug"],
                            source_file=meta["source_file"],
                            category="density_outlier",
                            severity="medium",
                            rule_id="batch_edit_rate_outlier",
                            line=None,
                            sample=f"edit_rate={meta['edit_rate']:.4f} > threshold={threshold:.4f}",
                            detail=(
                                f"Edit rate {meta['edit_rate']:.4f} exceeds batch threshold "
                                f"max(median+3*IQR, {_MIN_BATCH_OUTLIER_RATE:.2f}) = {threshold:.4f} "
                                f"(med={med:.4f}, iqr={iqr:.4f}, approved_edits={meta['approved_edits']}, "
                                f"batch_n={len(valid_rates)})"
                            ),
                        )
                    )

    # Finalize per-book summaries (deterministic ordering & cap) and aggregate batch totals
    books: list[BookAuditSummary] = []
    all_anomalies: list[AuditFinding] = []
    cat_counter: Counter[str] = Counter()
    sev_counter: Counter[str] = Counter()

    for meta, book_findings in staged:
        book_findings.sort(
            key=lambda f: (
                _SEVERITY_RANK[f.severity],
                _CATEGORY_PRIORITY[f.category],
                f.line if f.line is not None else -1,
                f.rule_id,
                f.sample,
                f.detail,
            )
        )
        capped = tuple(book_findings[:max_findings_per_book])
        summary = BookAuditSummary(
            book_slug=meta["book_slug"],
            log_path=meta["log_path"],
            report_path=meta["report_path"],
            reader_path=meta["reader_path"],
            lines_total=meta["lines_total"],
            approved_edits=meta["approved_edits"],
            review_edits=meta["review_edits"],
            review_queue_count=meta["review_queue_count"],
            edit_rate=meta["edit_rate"],
            incomplete=meta["incomplete"],
            report_verdict=meta["report_verdict"],
            findings=capped,
            top_reasons=meta["top_reasons"],
        )
        books.append(summary)
        for f in capped:
            all_anomalies.append(f)
            cat_counter[f.category] += 1
            sev_counter[f.severity] += 1

    all_anomalies.sort(
        key=lambda f: (
            _SEVERITY_RANK[f.severity],
            _CATEGORY_PRIORITY[f.category],
            f.book_slug,
            f.line if f.line is not None else -1,
            f.rule_id,
            f.sample,
            f.detail,
        )
    )

    top_deleted_tokens = [
        {"token": tok, "count": cnt, "books": batch_del_books[tok]}
        for tok, cnt in sorted(
            batch_del_counts.items(), key=lambda kv: (-kv[1], -batch_del_books[kv[0]], kv[0])
        )[:_TOP_DELETED_TOKENS_LIMIT]
    ]

    return BatchAuditReport(
        scanned_logs=len(books),
        flagged_books=sum(1 for b in books if b.findings),
        findings_by_category={cat: cat_counter.get(cat, 0) for cat in AUDIT_CATEGORIES},
        findings_by_severity={sev: sev_counter.get(sev, 0) for sev in AUDIT_SEVERITIES},
        top_deleted_tokens=top_deleted_tokens,
        books=tuple(books),
        anomalies=tuple(all_anomalies),
    )


_EXPECTED_BEHAVIOR_BY_RULE: dict[str, str] = {
    "lexicon_proper_noun_collision": "Must preserve book-specific proper noun without deletion.",
    "lexicon_cjk_name_or_idiom": "Must preserve protected CJK name/title/idiom token without deletion.",
    "lexicon_modern_token": "Must preserve legitimate modern/tech/CJK-Latin token without deletion.",
    "lexicon_clean_prose_collision": "Must preserve recurring clean prose token without deletion.",
    "damage_chapter_heading": "Must preserve chapter heading intact.",
    "damage_litrpg_panel": "Must preserve LitRPG status/attribute panel intact.",
    "damage_chinese_year": "Must preserve Chinese calendar year intact.",
    "damage_hexagram": "Must preserve I-Ching hexagram/trigram symbol intact.",
    "damage_math_science": "Must preserve mathematical equation, exponent, or scientific unit intact.",
    "damage_kaomoji": "Must preserve kaomoji emoticon intact.",
    "corrupt_edit_log": "Edit log must be valid UTF-8 JSON matching BookEditLog schema.",
    "corrupt_wash_report": "Sibling wash report must be valid UTF-8 JSON matching WashReport schema.",
    "unreadable_reader_file": "Reader edition file must be readable and within configured size limits.",
    "residual_pua": "Washed reader edition must not retain undecoded PUA characters.",
    "residual_replacement_char": "Washed reader edition must not retain U+FFFD replacement characters.",
    "residual_url_lines": "Washed reader edition must strip piracy/deformed URL lines.",
}


def _expected_behavior_for(finding: AuditFinding) -> str:
    if finding.rule_id in _EXPECTED_BEHAVIOR_BY_RULE:
        return _EXPECTED_BEHAVIOR_BY_RULE[finding.rule_id]
    if finding.rule_id.startswith("residual_attack_"):
        return f"Washed reader edition must eliminate confirmed residual attack ({finding.rule_id.removeprefix('residual_attack_')})."
    if finding.rule_id.startswith("chapter_health_"):
        return "Investigate structural chapter defect in washed reader edition."
    if finding.category == "density_outlier":
        return "Investigate abnormal edit density, incomplete run, or failing wash verdict."
    return "Inspect and prevent regression on this anomaly case."


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".nw_tmp_", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def export_golden_fixtures(
    report: BatchAuditReport,
    out_path: Path,
    *,
    max_cases: int = 100,
    categories: Sequence[str] | None = None,
) -> int:
    """Export deduplicated high/medium anomaly cases atomically as deterministic JSON or JSONL fixtures."""
    if type(max_cases) is bool or not isinstance(max_cases, int) or max_cases < 0:
        raise ValueError(f"max_cases must be a non-negative integer, got {max_cases!r}")

    allowed_categories: set[str] | None = None
    if categories is not None:
        if isinstance(categories, (str, bytes)):
            raise ValueError("categories must be a sequence of category names, not a bare string")
        allowed_categories = set()
        for cat in categories:
            if not isinstance(cat, str) or cat not in _VALID_CATEGORIES:
                raise ValueError(f"Unknown audit category: {cat!r}")
            allowed_categories.add(cat)

    seen_keys: set[tuple[str, str, str, str]] = set()
    cases: list[dict[str, Any]] = []

    ordered = sorted(
        report.anomalies,
        key=lambda f: (
            _SEVERITY_RANK[f.severity],
            _CATEGORY_PRIORITY[f.category],
            f.book_slug,
            f.rule_id,
            f.line if f.line is not None else -1,
            f.sample,
            f.detail,
        ),
    )

    for f in ordered:
        if len(cases) >= max_cases:
            break
        if f.severity not in ("high", "medium"):
            continue
        if allowed_categories is not None and f.category not in allowed_categories:
            continue
        dedup_key = (f.category, f.rule_id, f.sample, f.detail)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        cases.append(
            {
                "book_slug": f.book_slug,
                "category": f.category,
                "severity": f.severity,
                "rule_id": f.rule_id,
                "line": f.line,
                "sample": f.sample,
                "detail": f.detail,
                "expected_behavior": _expected_behavior_for(f),
            }
        )

    out_p = Path(out_path)
    if out_p.suffix.lower() in (".jsonl", ".ndjson"):
        lines = [
            escape_json_line_separators(json.dumps(case, ensure_ascii=False, separators=(",", ":")))
            for case in cases
        ]
        payload = ("\n".join(lines) + "\n") if lines else ""
    else:
        payload = escape_json_line_separators(json.dumps(cases, ensure_ascii=False, indent=2)) + "\n"

    _atomic_write_text(out_p, payload)
    return len(cases)


def _md_cell(value: str, *, max_len: int = 80) -> str:
    s = value.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").strip()
    if len(s) > max_len:
        s = s[: max(0, max_len - 3)] + "..."
    return s.replace("|", "\\|").replace("`", "'")


def format_audit_summary_markdown(report: BatchAuditReport) -> str:
    """Render a concise, human-readable Markdown audit summary for CLI stdout or reports."""
    total_anomalies = len(report.anomalies)
    lines: list[str] = [
        "# Novel-Wash Edit Log Audit Summary",
        "",
        f"- **Scanned logs**: {report.scanned_logs}",
        f"- **Flagged books**: {report.flagged_books}",
        f"- **Total anomalies**: {total_anomalies}",
        "",
        "## Findings by Category",
        "",
        "| Category | Count |",
        "| --- | ---: |",
    ]
    for cat in AUDIT_CATEGORIES:
        lines.append(f"| `{cat}` | {report.findings_by_category.get(cat, 0)} |")

    lines.extend(
        [
            "",
            "## Findings by Severity",
            "",
            "| Severity | Count |",
            "| --- | ---: |",
        ]
    )
    for sev in AUDIT_SEVERITIES:
        lines.append(f"| `{sev}` | {report.findings_by_severity.get(sev, 0)} |")

    lines.extend(["", "## Top Deleted Tokens", ""])
    if report.top_deleted_tokens:
        lines.extend(["| Token | Count | Books |", "| --- | ---: | ---: |"])
        for entry in report.top_deleted_tokens[:15]:
            tok = _md_cell(str(entry.get("token", "")), max_len=48)
            lines.append(f"| `{tok}` | {entry.get('count', 0)} | {entry.get('books', 0)} |")
    else:
        lines.append("_No deleted tokens recorded._")

    flagged = [b for b in report.books if b.findings]
    flagged.sort(
        key=lambda b: (
            -sum(1 for f in b.findings if f.severity == "high"),
            -len(b.findings),
            -b.edit_rate,
            b.book_slug,
        )
    )
    lines.extend(["", "## Worst Flagged Books", ""])
    if flagged:
        lines.extend(
            [
                "| Book | Findings (High) | Edit Rate | Verdict | Top Rules |",
                "| --- | ---: | ---: | --- | --- |",
            ]
        )
        for b in flagged[:15]:
            high_cnt = sum(1 for f in b.findings if f.severity == "high")
            rule_counts = Counter(f.rule_id for f in b.findings)
            top_rules = ", ".join(
                f"{rid}({cnt})" for rid, cnt in sorted(rule_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            )
            verdict_str = b.report_verdict or ("incomplete" if b.incomplete else "-")
            lines.append(
                f"| `{_md_cell(b.book_slug, max_len=40)}` "
                f"| {len(b.findings)} ({high_cnt}) "
                f"| {b.edit_rate:.4f} "
                f"| `{_md_cell(verdict_str, max_len=20)}` "
                f"| {_md_cell(top_rules, max_len=60)} |"
            )
    else:
        lines.append("_No flagged books._")

    return "\n".join(lines) + "\n"
