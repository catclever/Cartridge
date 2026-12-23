"""
Bilingual LLM Prompt Templates for Slot 4 `Concepts v2` Extraction, Synthesis, SVO Locking,
Lint Repair, and Step 2 Persona Epistemic Overlays (`pipeline/miners/capsules/prompts.py`).
"""

_EXTRACT_SYS_ZH = (
    "你是一位叙事知识图谱与原子胶囊构建专家（Slot 4 Concepts v2 · Step 1 全书客观世界底座 world_base）。"
    "严格基于提供的原著文本片段抽取自洽完整的原子设定胶囊，绝不编造片段之外的设定。"
    "严格禁止使用 Markdown 列表/标题、禁止第四面墙剧透语（如“勿剧透”“尚未发生”）、"
    "禁止事后补丁式负向描述（如“此时双耳完好”“尚未开店”）。严格输出 JSON。"
)

_EXTRACT_USER_ZH = """[PASS_TYPE]: CHUNK_EXTRACTION
[STAGE]: {stage_num} ({stage_label})
[KNOWN_IP]: {known_ip}
[FOCUS_ENTITIES]: {focus_entities}
[PRIOR_LEDGER] (仅来自 stage <= {prev_stage} 的已提交规范标题，引用已有事物时必须严格复用其 canonical_title):
{prior_ledger}

请从以下原著片段中抽取**完整自洽的 `world_base` 全书客观世界底座胶囊**（供无角色视角切换的全局问答与推理使用）：
要求：
1. 每条 `prose_summary` 必须为 60-110 token 的纯散文连贯叙述（严禁 `- `、`1.`、`###` 列表与标题）。遵循**“单句单事”短句原则**：拆写为 2–4 句简洁短句，每句只陈述 1 个核心实体或因果事件；严禁用分号（`；`/`;`）把多个无关实体缝合进同一超长句。
2. `canonical_title` 必须采用**自然简练的实体、器物或核心事件全称**（建议 3–8 个汉字，绝不超过 12 字；如“B612小行星”“猴面包树”“狐狸的驯服仪式”“沙漠水井”“雾灯司”“沧澜密匣”）。严禁使用“XX清理”“XX拒用与告白”“XX守望嘱托”等冗长动宾总结句式，也严禁使用“事件”“真相”等泛词。
3. **完整性铁律**：必须将原著中人物的真实情感变化、心理转折、以及“起初误解→后来醒悟”的完整心路弧光**完整保留在 `world_base` 正文中**，绝不要人为截留或藏匿到私人视角卡片中。
4. 严禁使用任何事后反推补丁（如“双耳完好”“尚未开店”）或第四面墙剧透词（如“勿剧透”“后续尚未发生”）。
5. 若本阶段新事件取代或终结了早先阶段的临时状态（如战时体制取代平日常态），或某核心设定进入全新阶段需要迭代更新，请在 `supersedes_topic` 中填写被取代的早期 `topic_key` 或复用其规范标题。
6. 情感余晖 `afterglow_impulse`：对带有情感基调或情绪转折的条目，标注 1-2 个主导情绪维度及强度（0.3–0.9，如 `{{"warmth": 0.6, "wonder": 0.4}}` 或 `{{"sorrow": 0.7, "vigilance": 0.5}}`）；仅当纯粹是客观机制背景时可留 `{{}}`。
7. `linked_titles` 仅收录自然专名、器物名或简练事件标题，并在 `prose_summary` 中按自然语序顺畅嵌入，避免生硬拼接。

文本片段：
{chunk_text}

严格输出 JSON：
{{
  "items": [
    {{
      "topic_key": "stable_snake_case_key",
      "canonical_title": "B612小行星",
      "granularity": "overview | detail",
      "salience": "core | supporting | ephemeral",
      "prose_summary": "60-110 token 完整自洽的纯散文内容",
      "linked_titles": ["猴面包树"],
      "supersedes_topic": null,
      "afterglow_impulse": {{"warmth": 0.6, "wonder": 0.4}}
    }}
  ]
}}"""

_INLINE_GAP_ADDENDUM_ZH = """
[INLINE_PERSPECTIVE_MODE]: 若设定了 `[TARGET_PERSONAS]`（{personas}），且片段中存在客观真相与该人物当前受限认知/秘密动机之间的视角差，请额外在该条目中输出 `perspective_gap` 对象（含 `persona_id`, `topic_key`, `objective_title`, `subjective_title`, `objective_summary`, `subjective_summary`, `afterglow_impulse`）。严禁在 `subjective_title` 或 `subjective_summary` 中使用“不知道/没察觉/毫无所知+隐藏真相”或“不知X/未知的X”式粉红大象负向剧透句式，仅以正向受限信念陈述表面所见所信。"""

_EXTRACT_SYS_EN = (
    "You are an expert Slot 4 Concepts v2 atomic lore capsule architect (Step 1 whole-book world_base). "
    "Extract complete, self-contained facts strictly grounded in the given book excerpt without fabricating outside lore. "
    "NEVER use Markdown lists or headings, fourth-wall spoiler phrasing, or hindsight negative patches "
    "(e.g., 'not yet opened', 'ears still intact'). Output strict JSON only."
)

_EXTRACT_USER_EN = """[PASS_TYPE]: CHUNK_EXTRACTION
[STAGE]: {stage_num} ({stage_label})
[KNOWN_IP]: {known_ip}
[FOCUS_ENTITIES]: {focus_entities}
[PRIOR_LEDGER] (canonical titles committed in stages <= {prev_stage}; reuse exact titles when referencing prior entities):
{prior_ledger}

Extract **complete, self-contained `world_base` objective lore items** (supporting persona-free whole-book inference; `overview` for major arcs, `detail` for key events/factions/artifacts):
Rules:
1. Write `prose_summary` as 60-110 tokens of pure flowing prose (NO bullets, NO numbered lists, NO headings). Follow the **Single-Event Short Sentence** rule: write 2–4 clear, concise sentences (one entity or causal event per sentence), and avoid semicolons (`;`) that stitch multiple unrelated entities into one mega-sentence.
2. Choose **natural, concise canonical titles** (2-5 words, strictly <= 7 words; e.g., 'Asteroid B612', 'Baobab Trees', 'Fox Taming Ritual', 'Desert Well', 'Azure Coffer'). NEVER write clunky summary-clause titles or generic stopwords like 'Event' or 'Truth'.
3. **Completeness Mandate**: Keep ALL book-grounded character emotions, psychological shifts, and 'initially misunderstood -> later realized' arcs completely inside `world_base`; NEVER withhold or strip them into private cards.
4. Strictly avoid hindsight negative patches ('not yet opened', 'has not lost') and fourth-wall phrases ('no spoilers', 'do not mention future').
5. If this stage supersedes or evolves an earlier stage state, set `supersedes_topic` to the earlier `topic_key` or reuse its canonical title.
6. Annotate `afterglow_impulse` with 1-2 emotional tones in 0.3-0.9 (e.g., `{{"warmth": 0.6, "wonder": 0.4}}` or `{{"sorrow": 0.7, "vigilance": 0.5}}`) whenever emotionally resonant; use `{{}}` only for dry neutral background facts.
7. Include only natural entity, artifact, or concise event titles in `linked_titles` and weave them naturally into prose without awkward syntactic gluing.

Excerpt:
{chunk_text}

Output strict JSON:
{{
  "items": [
    {{
      "topic_key": "stable_snake_case_key",
      "canonical_title": "Asteroid B612",
      "granularity": "overview | detail",
      "salience": "core | supporting | ephemeral",
      "prose_summary": "60-110 tokens of complete pure flowing prose",
      "linked_titles": ["Baobab Trees"],
      "supersedes_topic": null,
      "afterglow_impulse": {{"warmth": 0.6, "wonder": 0.4}}
    }}
  ]
}}"""

_INLINE_GAP_ADDENDUM_EN = """
[INLINE_PERSPECTIVE_MODE]: When `[TARGET_PERSONAS]` ({personas}) is provided and a character holds a limited or private view diverging from objective truth, attach `perspective_gap` (`persona_id`, `topic_key`, `objective_title`, `subjective_title`, `objective_summary`, `subjective_summary`, `afterglow_impulse`). NEVER write Pink-Elephant negative-epistemic denials ('unaware of/never noticed/has no idea + secret') or 'Unknown X' titles in `subjective_title`/`subjective_summary`; state ONLY affirmative surface beliefs."""

_OVERLAY_SYS_ZH = (
    "你是一位认知隔离与人物主观覆写层架构师（Slot 4 Concepts v2 · Step 2 character_private Epistemic Overlay）。"
    "你的任务是为已构建好的全书 `world_base` 识别并生成严格受限于「信息不对称」的 `character_private` 认知覆写胶囊。"
    "严禁为人物已知的普通情感或公开事实制造冗余卡片；严禁使用「不知道/没察觉/毫无所知+秘密」式粉红大象负向剧透，"
    "仅以正向受限信念陈述表面所见所信；严禁使用 Markdown 列表、第四面墙剧透词或事后补丁。严格输出 JSON。"
)

_OVERLAY_USER_ZH = """[PASS_TYPE]: PERSONA_OVERLAY_PASS
[WORLD_ID]: {world_id}
[TARGET_PERSONA]: {persona_id}
[STAGE_LABELS]: {stage_labels}
{stage_context_block}
以下为当前已提交的全部 `world_base` 客观胶囊列表（含 `capsule_id`, `title`, `min_stage`, `max_stage`, `text`）：
{world_base_json}

请严格遵守以下五条铁律，为 `{persona_id}` 生成**精炼稀疏、仅处理真正信息不对称**的 `character_private` 覆写胶囊列表（若不存在真正的信息盲区，请直接返回 `"overrides": []`）：
1. **严格信息不对称门禁（反上帝视角）**：只有当扮演 `{persona_id}` 在 `[min_stage, max_stage]` 阶段直接读取某条 `world_base` 胶囊正文会泄露**幕后秘密、他人的隐藏动机、尚未揭晓的后续/跨视角真相、或该人物当时绝不可能知道的盲区**时，才为其生成覆写卡片。严禁为普通情感、公开事件、或 `{persona_id}` 自己当时就已经清楚的想法重复建卡！
2. **认知演化与按期退场（`min_stage`, `max_stage`）**：必须依据故事阶段设置准确的生效区间（不可越出目标 `world_base` 的阶段范围）；只要后续某个阶段 `{persona_id}` 得知了真相或消除了误解，就**必须**把 `max_stage` 设为真相揭晓前一阶段（例如 Stage 3 才明白真相，则 `min_stage=1, max_stage=2`），使主观误解按期退场。
3. **强制锚点继承**：每条主观覆写胶囊的 `subjective_title` 或 `subjective_text` **必须原样包含**目标 `world_base` 胶囊的规范 `title` 或其中的核心专名/事件锚点词，以便检索层稳定同时召回客观与主观胶囊并触发覆写。
4. **严禁“粉红大象”负向剧透（Affirmative Limited-Belief Only / Zero Pink-Elephant Denial）**：绝不可用“不知道/没察觉/毫无所知/从未听说/浑然不知/无从想象 + [隐藏秘密]”或“不知X”“未知的X”式标题来描述盲区——一旦写出隐藏秘密本身，哪怕加了否定词也会进入模型注意力窗口导致剧透！必须改用**纯正向受限信念**纯散文，只陈述 `{persona_id}` 在 `[min_stage, max_stage]` 表面真正所见、所闻与真诚相信的内容（同时自然嵌入目标锚点名词；对于尚未亲历或未目击的事物，仅按该人物已知常识或表面日常印象陈述），绝不提及未察觉的隐秘动机、遗漏部件、秘密协议、强忍的不舍或未来结局。
5. **单句单事短句（严禁超长缝合句）**：`subjective_text` 应拆写为 2–4 句简洁短句（60-110 token），每句只陈述 1 个核心实体或因果事件；严禁用分号（`；`/`;`）将多个无关实体缝合为超长复合句。

严格输出 JSON：
{{
  "overrides": [
    {{
      "target_capsule_id": "目标 world_base 的精确 capsule_id",
      "perspective_topic_key": "stable_snake_case_topic_key",
      "subjective_title": "含目标核心锚点的正向简练标题（严禁使用“不知X”“未知的X”）",
      "subjective_text": "60-110 token 纯散文正向受限信念（只陈述表面所见所信并自然嵌入目标锚点词，绝不提及任何隐藏秘密或负向否定词）",
      "min_stage": 1,
      "max_stage": 2,
      "afterglow_impulse": {{"pride": 0.5, "confusion": 0.4}},
      "reason": "简述为何在该阶段区间存在硬性信息不对称"
    }}
  ]
}}"""

_OVERLAY_SYS_EN = (
    "You are an epistemic isolation and persona overlay architect (Slot 4 Concepts v2 · Step 2 character_private Overlay). "
    "Generate sparse, strictly information-asymmetric `character_private` overrides on top of an existing `world_base`. "
    "NEVER create redundant private cards for ordinary emotions or public facts the persona already knows. "
    "NEVER write 'Pink Elephant' negative-epistemic denials ('unaware of/never noticed/has no idea + [secret]'); "
    "state ONLY affirmative limited beliefs. NEVER use Markdown lists, fourth-wall spoiler phrasing, or hindsight negative patches. "
    "Output strict JSON only."
)

_OVERLAY_USER_EN = """[PASS_TYPE]: PERSONA_OVERLAY_PASS
[WORLD_ID]: {world_id}
[TARGET_PERSONA]: {persona_id}
[STAGE_LABELS]: {stage_labels}
{stage_context_block}
Here are all existing `world_base` objective capsules (`capsule_id`, `title`, `min_stage`, `max_stage`, `text`):
{world_base_json}

Generate sparse `character_private` overrides for `{persona_id}` strictly obeying all 5 rules (return `"overrides": []` if no genuine blind spots exist):
1. **Hard Information-Asymmetry Gate (Anti-God's-Eye)**: Emit an override ONLY when exposing that `world_base` capsule verbatim while role-playing `{persona_id}` at `[min_stage, max_stage]` would leak behind-the-scenes secrets, another character's hidden motives, unrevealed future/external facts, or epistemic blind spots `{persona_id}` genuinely CANNOT know at that stage. NEVER duplicate ordinary emotions, public events, or thoughts `{persona_id}` already openly experiences!
2. **Epistemic Evolution & Retirement (`min_stage`, `max_stage`)**: Constrain `[min_stage, max_stage]` inside the target `world_base` capsule's span. Whenever a later stage resolves the blind spot or reveals the truth, you MUST set `max_stage` to the stage prior to revelation (e.g., `min_stage=1, max_stage=2` if Stage 3 reveals the truth) so the subjective override retires cleanly.
3. **Mandatory Anchor Inheritance**: `subjective_title` or `subjective_text` MUST verbatim contain the target `world_base` capsule's canonical `title` or core distinctive entity/event anchor noun(s) so `AutoTermIndex` co-retrieves both and triggers override reliably.
4. **Zero "Pink Elephant" Negative-Epistemic Spoilers (Affirmative Limited-Belief Only)**: NEVER write blind-spot cards as "unaware of / never noticed / has no idea / oblivious to / never heard of + [hidden secret]" or titles like "Unaware of X" / "Unknown X"—naming the hidden secret inside a negative clause still injects it into model attention and causes spoilers! Write pure **affirmative limited-belief prose** stating ONLY what `{persona_id}` genuinely sees, hears, or sincerely believes on the surface during `[min_stage, max_stage]` (while cleanly weaving in the target anchor noun—e.g., framing an unwitnessed anchor as an ordinary/mundane detail within surface experience), with ZERO mention of hidden secrets, concealed feelings, missing straps/parts, secret pacts, or future fates.
5. **Single-Event Short Sentences**: Write `subjective_text` as 2–4 clear, concise sentences (60-110 tokens), keeping one entity or causal event per sentence; avoid semicolons (`;`) that stitch multiple unrelated entities into one mega-sentence.

Output strict JSON:
{{
  "overrides": [
    {{
      "target_capsule_id": "exact_world_base_capsule_id",
      "perspective_topic_key": "stable_snake_case_topic_key",
      "subjective_title": "Concise affirmative title containing target anchor (NEVER 'Unknown X' or 'Unaware of X')",
      "subjective_text": "60-110 tokens of pure affirmative limited-belief prose stating only surface observations/beliefs while embedding the target anchor noun (ZERO mention of hidden secrets)",
      "min_stage": 1,
      "max_stage": 2,
      "afterglow_impulse": {{"pride": 0.5, "confusion": 0.4}},
      "reason": "Brief justification of hard information asymmetry during [min_stage, max_stage]"
    }}
  ]
}}"""

_SYNTH_USER_ZH = """[PASS_TYPE]: STAGE_SYNTHESIS
[STAGE]: {stage_num}
请将同一主题“{canonical_title}”（granularity={granularity}）跨片段抽取的多段碎片合并为**唯一一条**连贯纯散文胶囊（60-110 token，绝对不超过 180 token）。
- 同时给出简练自然的 3–8 字规范标题 `canonical_title`（若原标题已简练准确可直接沿用，绝不要写成冗长摘要长句）。
- 遵循“单句单事”原则：拆写为 2–4 句简洁短句（每句只陈述 1 个实体或因果事件），避免使用分号（`；`/`;`）将多个无关实体缝合成超长句。
[CANONICAL_TITLES]（正文中引用这些概念时必须原样拼写且顺畅自然融入）：
{canonical_titles}
碎片内容：
{fragments}

严格输出 JSON：
{{"canonical_title": "{canonical_title}", "prose_summary": "合并后的纯散文胶囊正文"}}"""

_SYNTH_USER_EN = """[PASS_TYPE]: STAGE_SYNTHESIS
[STAGE]: {stage_num}
Consolidate these multi-chunk fragments for "{canonical_title}" (granularity={granularity}) into ONE cohesive pure-prose capsule (60-110 tokens, strictly <= 180 tokens, no bullets).
- Also return a concise natural `canonical_title` (2-5 words, never a verbose summary clause).
- Follow the **Single-Event Short Sentence** rule: write 2–4 clear, concise sentences (one entity or causal event per sentence), and avoid semicolons (`;`) that stitch multiple unrelated entities into one mega-sentence.
[CANONICAL_TITLES] (preserve exact spelling naturally when referenced):
{canonical_titles}
Fragments:
{fragments}

Output strict JSON:
{{"canonical_title": "{canonical_title}", "prose_summary": "consolidated pure prose summary"}}"""

_SVO_USER_ZH = """[PASS_TYPE]: SVO_LOCK_PASS
[KNOWN_IP]: {known_ip}
请对以下候选胶囊执行「主谓宾与伪装因果显式锁定（SVO Lock）」精修，防止预训练先验误连角色关系：
- 每条关键关系必须显式写成「[主体] + [关系动作] + [真实对象] + [表面伪装/变形原因]」（例如：“莱姆斯·卢平在七个波特行动中负责护送饮下复方汤剂扮作哈利的乔治·韦斯莱”）。
- 严格保留原有 `capsule_id` 与 `[CANONICAL_TITLES]` 中的规范标题拼写，保持纯散文（60-110 token，无列表、无事后补丁、无第四面墙词）。
- 遵循“单句单事”原则：拆写为 2–4 句简洁短句，每句只聚焦 1 个核心实体或因果事件，严禁用分号（`；`/`;`）将多个无关实体缝合为超长复合句。
[CANONICAL_TITLES]: {canonical_titles}
待精修胶囊：
{capsules_json}

严格输出 JSON：
{{"capsules": [{{"capsule_id": "...", "text": "..."}}]}}"""

_SVO_USER_EN = """[PASS_TYPE]: SVO_LOCK_PASS
[KNOWN_IP]: {known_ip}
Refine these candidate capsules with explicit Subject-Verb-Object & Disguise Cause locking so pretraining priors never mis-stitch relationships:
- State critical interactions explicitly as `[Subject] + [Relationship Verb] + [True Object] + [Surface Disguise Cause]`.
- Keep exact `capsule_id`s and exact `[CANONICAL_TITLES]` spelling, pure prose (60-110 tokens, no Markdown lists, no hindsight patches, no fourth-wall phrases).
- Follow the **Single-Event Short Sentence** rule: write 2–4 clear, concise sentences (one entity or causal event per sentence), and avoid semicolons (`;`) that stitch multiple unrelated entities into one mega-sentence.
[CANONICAL_TITLES]: {canonical_titles}
Capsules:
{capsules_json}

Output strict JSON:
{{"capsules": [{{"capsule_id": "...", "text": "..."}}]}}"""

_REPAIR_USER_ZH = """[PASS_TYPE]: LINT_REPAIR_PASS
以下胶囊未通过数据体检（CapsuleDataLinter），请根据每条诊断信息与规范标题表进行最小化定向修复：
- 超长（>180 token）请精炼至 60-110 token；过短（<20 token）请补充原著已有细节至 60-90 token；
- 消除任何 Markdown 列表/标题、事后反推补丁（“双耳完好”“尚未开店”等）与第四面墙用语；
- 若出现标题别名变体（`ONE_HOP_DANGLING_OR_VARIANT_REF`），替换为 `[CANONICAL_TITLES]` 中的精确全称；
- 若出现主观视角缺少锚点（`SUBJECTIVE_ANCHOR_MISSING_WARNING`），请在 `title` 或 `text` 中自然嵌入目标 `world_base` 胶囊的规范标题或核心专名；
- 若出现“粉红大象”负向剧透警告（`SUBJECTIVE_PINK_ELEPHANT_SPOILER_WARNING`），彻底删除所有“不知道/没察觉/毫无所知/不知X/真实动机/竟漏画”等负向揭示短语及隐藏秘密本身，改写为仅陈述当时表面所见所信的纯正向受限信念散文（保留目标锚点词）；
- 若出现超长多实体复合句告警（`COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY`），请将其定向拆分为 2–4 句“单句单事”简洁短句（以 `。` 分隔，每句只陈述 1 个实体或因果事件，消除分号缝合），同时完整保留所有原著事实、`[CANONICAL_TITLES]` 精确拼写与 60-110 token 篇幅要求。
[CANONICAL_TITLES]: {canonical_titles}
待修复胶囊及诊断：
{flagged_json}

严格输出 JSON：
{{"capsules": [{{"capsule_id": "...", "title": "...", "text": "..."}}]}}"""

_REPAIR_USER_EN = """[PASS_TYPE]: LINT_REPAIR_PASS
The following capsules triggered `CapsuleDataLinter` issues. Perform targeted repairs strictly following the diagnostics:
- Trim >180-token capsules to 60-110 tokens; expand <20-token capsules using grounded details to 60-90 tokens;
- Remove any Markdown list syntax, hindsight negative patches, or fourth-wall phrases;
- Replace shortened/variant title references with exact titles from `[CANONICAL_TITLES]`;
- If `SUBJECTIVE_ANCHOR_MISSING_WARNING` is flagged, weave the target `world_base` canonical title or core anchor noun naturally into `title` or `text`;
- If `SUBJECTIVE_PINK_ELEPHANT_SPOILER_WARNING` is flagged, completely strip all negative-epistemic denial phrases ("unaware of", "never noticed", "has no idea", etc.) AND the hidden secret itself, rewriting as pure affirmative limited-belief prose stating only surface observations/beliefs while preserving the target anchor noun;
- If `COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY` is flagged, split the ultra-long or semicolon-stitched sentence into 2–4 concise single-event short sentences separated by `.` (one entity or causal event per sentence) while preserving all grounded facts, exact `[CANONICAL_TITLES]` spelling, and the 60-110 token budget.
[CANONICAL_TITLES]: {canonical_titles}
Flagged capsules:
{flagged_json}

Output strict JSON:
{{"capsules": [{{"capsule_id": "...", "title": "...", "text": "..."}}]}}"""

__all__ = [
    "_EXTRACT_SYS_EN",
    "_EXTRACT_SYS_ZH",
    "_EXTRACT_USER_EN",
    "_EXTRACT_USER_ZH",
    "_INLINE_GAP_ADDENDUM_EN",
    "_INLINE_GAP_ADDENDUM_ZH",
    "_OVERLAY_SYS_EN",
    "_OVERLAY_SYS_ZH",
    "_OVERLAY_USER_EN",
    "_OVERLAY_USER_ZH",
    "_REPAIR_USER_EN",
    "_REPAIR_USER_ZH",
    "_SVO_USER_EN",
    "_SVO_USER_ZH",
    "_SYNTH_USER_EN",
    "_SYNTH_USER_ZH",
]
