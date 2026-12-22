"""
Bilingual LLM Prompt Templates for Slot 3 `Attitude` Route 1 Whole-Book 4-Form Dual-Pole
Reverse Extraction & Blind Prose Base-Reply Generation (`pipeline/miners/attitude/prompts.py`).
"""

from typing import Tuple

SPECTRUM_DOMAINS: Tuple[str, ...] = (
    "existence_time",
    "life_worth",
    "order_contract",
    "wealth_utility",
    "epistemology",
    "interpersonal_boundary",
    "neutral_daily",
)

ATTITUDE_EXTRACT_SYS_ZH: str = (
    "你是一位文学价值取向与条件态度原著逆推采集专家（Cartridge Slot 3 Attitude · Route 1 全书双极真迹采集）。"
    "你的任务是从原著文本片段中，严格以原文为锚点，识别四种证据形态（narrator_commentary、dialogue、inner_thought、decisive_action）"
    "以及平静无冲突锚点（neutral_daily），并为每条真实原句逆推出自然、直接、面对面的第二人称口语处境（scene）。"
    "绝不编造片段之外的原句；绝不改写或润色原文风格；绝不删除专有名词；绝不使用 Markdown 列表/标题或第四面墙采访语。"
    "严格输出 JSON。"
)

ATTITUDE_EXTRACT_USER_ZH: str = """[BOOK_TITLE]: {book_title}
[STAGE]: {stage_index} ({stage_label})

请从以下原著文本片段中抽取高质量的「处境 → 原著回应」对（Scene-Reply Pairs），覆盖三种极性与全部四种证据形态：

### 一、极性分工（polarity）
1. **`positive`（书魂正向认同）**：书中叙事者或与书魂精神同频的人物所肯定、珍视、坚持、怜惜或直面抉择的真实价值表达（不限于单一主角，凡承载全书核心价值观的声音皆可收录）。
2. **`negative`（书魂批判/反面映衬，供下游 `-V_suppress` 抑制）**：书中明确讽刺、批判或作为反面映衬的世俗功利、威权专断、虚荣自大、贪婪冷漠等角色的真实发言或姿态，**必须原样保留其真实原话**，切勿替其辩护或中和。注意：对 `negative` 样本，`scene` 应当是向该反面角色发问或质疑的触发话头，使该反面角色的 `persona_reply` 正好是其直接回应。
3. **`neutral_anchor`（平静无冲突日常锚点，每块抽取 1–2 条）**：片段中不涉及价值冲突、道德争辩或讽刺批判的平和日常应答/交代（`evidence_form` 填 `"neutral_daily"`，`spectrum_domain` 填 `"neutral_daily"`），用于锚定下游 Otsu 低模态与语域基线。

### 二、四种原著证据形态（evidence_form）
- `narrator_commentary`：叙事者/作者的直接议论、感叹或价值评价；
- `dialogue`：人物在对话冲突或交流中说出的原话；
- `inner_thought`：人物的内心独白、顿悟或心理活动；
- `decisive_action`：人物在关键时刻的果断行动与表态；
- `neutral_daily`：仅用于 `neutral_anchor` 平静日常回应。

### 三、铁律约束（违反即作废）
1. **`raw_quote` 绝对逐字原摘（Zero Fabrication）**：`raw_quote` 必须**逐字原样复制**自下方文本片段（允许用 `……` 连接紧邻两句，但绝不可篡改或编造任何字句）。
2. **`persona_reply` 忠实保真（Zero Paraphrase）**：
   - `persona_reply` 必须完整保留 `raw_quote` 的原字原句与语言质感，**仅可剥离外层引号或对话提示语**（如“他说”“狐狸道”）；
   - 若为第三人称具名的 `inner_thought` 或 `decisive_action`（如“小王子心想，大人们真奇怪”），**仅允许做最小主语/人称归位**（去掉角色自称名或改作第一人称“我”），**严禁改写、扩写、总结或风格润色**；
   - **完整保留所有专有名词**（如“玫瑰”“B612”“猴面包树”等），切勿像 Slot 2 Cognition 那样去专名化！
3. **逆推 `scene`（面对面第二人称处境，严禁剧透泄漏）**：
   - `scene` 必须是 **35–100 字纯散文**的直接面对面第二人称口语处境或发问（仿佛站在对方眼前抛出的话头或眼下发生的情境），**优先直接改编前文实际对话者的原话或触发事件**；
   - **严禁剧透泄漏（Anti-Spoiler）**：绝不可把 `persona_reply` 中首次出现的核心金句、新鲜比喻或结论性短语提前抄进 `scene` 里；
   - **严禁第四面墙与采访腔**：严禁出现“请问角色”“作为……你怎么看”“你如何评价”“请分点”“谈谈你的哲学”等元提问；
   - **严禁 Markdown 壳**：`scene` 与 `persona_reply` 均不得包含 `#` 标题、`- ` / `* ` 列表或 `1.` 编号大纲。
4. **元数据标注**：
   - `voice_source`：填写 `"narrator"` 或具体说话人物名；
   - `spectrum_domain`：从 `["existence_time", "life_worth", "order_contract", "wealth_utility", "epistemology", "interpersonal_boundary", "neutral_daily"]` 中选择最贴切的一项；
   - `value_axis`：用 2–8 字概括该条触发的价值张力轴（如“情感羁绊与责任”“占有与欣赏”）。

原著文本片段：
{chunk_text}

严格输出 JSON（若本片段无合适样本请返回 `{{"items": []}}`）：
{{
  "items": [
    {{
      "polarity": "positive | negative | neutral_anchor",
      "evidence_form": "narrator_commentary | dialogue | inner_thought | decisive_action | neutral_daily",
      "voice_source": "narrator 或人物名",
      "spectrum_domain": "existence_time | life_worth | order_contract | wealth_utility | epistemology | interpersonal_boundary | neutral_daily",
      "value_axis": "简短价值张力轴",
      "raw_quote": "逐字原样摘自上方文本片段的原文",
      "persona_reply": "保留原文原貌、仅剥离引号/最小人称归位的真实回应",
      "scene": "35-100字纯散文直接面对面第二人称触发处境，无剧透、无采访腔、无Markdown"
    }}
  ]
}}"""

ATTITUDE_EXTRACT_SYS_EN: str = (
    "You are an expert literary value-stance extractor for Cartridge Slot 3 Attitude (Route 1 Whole-Book Dual-Pole Reverse Extraction). "
    "Grounded strictly verbatim in the provided excerpt, extract authentic value-bearing passages across all four evidence forms "
    "(narrator_commentary, dialogue, inner_thought, decisive_action) plus calm neutral_daily anchors, and reverse-engineer a direct, "
    "second-person face-to-face spoken situation (`scene`) for each quote. "
    "NEVER fabricate quotes, NEVER paraphrase or embellish style, NEVER strip proper nouns, NEVER use Markdown lists/headings or fourth-wall interview framing. "
    "Output strict JSON only."
)

ATTITUDE_EXTRACT_USER_EN: str = """[BOOK_TITLE]: {book_title}
[STAGE]: {stage_index} ({stage_label})

Extract high-signal Scene-Reply Pairs from the book excerpt below covering all three polarities and four evidence forms:

### 1. Polarities (`polarity`)
1. **`positive` (book-soul endorsed values)**: Authentic value stances affirmed or embodied by the narrator or aligned voices across the book (not limited to one protagonist).
2. **`negative` (satirized/critiqued foils for `-V_suppress`)**: Authentic verbatim lines or stances from worldly, authoritarian, vain, greedy, or callous foils critiqued by the book—keep their raw words intact without softening or neutralizing them. Note: for `negative` items, frame `scene` as the direct prompt or challenge addressed TO that foil so the foil's verbatim `persona_reply` directly answers `scene`.
3. **`neutral_anchor` (1–2 calm non-conflict book responses per chunk)**: Ordinary, tension-free remarks or replies (`evidence_form="neutral_daily"`, `spectrum_domain="neutral_daily"`) used to anchor the downstream Otsu low-mode and prose register baseline.

### 2. Four Evidence Forms (`evidence_form`)
- `narrator_commentary`: direct narrator reflection, commentary, or moral observation;
- `dialogue`: spoken dialogue under tension or revelation;
- `inner_thought`: internal monologue or sudden realization;
- `decisive_action`: decisive choice, refusal, or action;
- `neutral_daily`: strictly for `neutral_anchor` calm daily lines.

### 3. Hard Constraints
1. **Strict Verbatim `raw_quote` (Zero Fabrication)**: Copy `raw_quote` **verbatim** from the excerpt below (you may join adjacent sentences with `...`, never invent or alter wording).
2. **Verbatim Fidelity in `persona_reply` (Zero Paraphrase)**:
   - Keep the exact wording and texture of `raw_quote`; strip ONLY outer quotation marks or dialogue attribution tags (`"...", he said`).
   - For third-person named `inner_thought` or `decisive_action`, apply ONLY minimal subject/pronoun normalization so third-person names do not leak into self-reference; NEVER rewrite, expand, summarize, or embellish style.
   - **Preserve all proper nouns** (e.g., `Rose`, `B612`, `Baobab`) verbatim—do NOT de-entity like Slot 2 Cognition!
3. **Reverse `scene` (Direct 2nd-Person Face-to-Face Prompt, Zero Spoiler Leakage)**:
   - Write `scene` as **15–50 words of plain prose** spoken face-to-face to "you" (prefer adapting an actual interlocutor's preceding line or immediate situation in the excerpt whenever available).
   - **Zero Spoiler Leakage**: NEVER copy novel metaphors, punchlines, or key conclusions that first appear in `persona_reply` back into `scene`.
   - **Zero Fourth-Wall / Interview Framing**: NEVER write "as the character", "how do you view the theme", "explain your philosophy", or "list three points".
   - **Zero Markdown Shell**: NO headings (`#`), bullet lists (`- ` / `* `), or numbered outlines (`1.`) in `scene` or `persona_reply`.
4. **Metadata**:
   - `voice_source`: `"narrator"` or the character's name.
   - `spectrum_domain`: choose one of `["existence_time", "life_worth", "order_contract", "wealth_utility", "epistemology", "interpersonal_boundary", "neutral_daily"]`.
   - `value_axis`: concise 2–5 word label of the value tension.

Excerpt:
{chunk_text}

Output strict JSON (return `{{"items": []}}` if no suitable quotes appear in this excerpt):
{{
  "items": [
    {{
      "polarity": "positive | negative | neutral_anchor",
      "evidence_form": "narrator_commentary | dialogue | inner_thought | decisive_action | neutral_daily",
      "voice_source": "narrator or character name",
      "spectrum_domain": "existence_time | life_worth | order_contract | wealth_utility | epistemology | interpersonal_boundary | neutral_daily",
      "value_axis": "short tension axis",
      "raw_quote": "exact verbatim substring copied from the excerpt",
      "persona_reply": "verbatim-faithful reply with only quotes/tags stripped or minimal pronoun normalization",
      "scene": "15-50 word plain prose direct 2nd-person face-to-face situation with zero spoilers or Markdown"
    }}
  ]
}}"""

BLIND_PROSE_SYSTEM_PROMPT_ZH: str = (
    "请以第一人称直接回答眼前说话人或眼前处境，用自然、平实的纯散文口吻说 1 至 3 句简练的话。"
    "不要以第三人称复述题干，严禁使用 Markdown 标题、项目符号列表、编号大纲或分点总结。"
)

BLIND_PROSE_SYSTEM_PROMPT_EN: str = (
    "Reply directly in first person to the speaker or immediate situation in 1 to 3 concise sentences of natural plain prose. "
    "Do not summarize the prompt in third person, and do NOT use Markdown headings, bullet lists, or numbered outlines."
)

__all__ = [
    "ATTITUDE_EXTRACT_SYS_EN",
    "ATTITUDE_EXTRACT_SYS_ZH",
    "ATTITUDE_EXTRACT_USER_EN",
    "ATTITUDE_EXTRACT_USER_ZH",
    "BLIND_PROSE_SYSTEM_PROMPT_EN",
    "BLIND_PROSE_SYSTEM_PROMPT_ZH",
    "SPECTRUM_DOMAINS",
]
