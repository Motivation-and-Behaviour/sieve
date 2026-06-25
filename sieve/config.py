# _______RAYYAN_________
RAYYAN_REVIEW_ID = 1723555
RAYYAN_LABELS = {
    "included": "Sieve Included",
    "excluded": "Sieve Excluded",
    "abstract_included": "Sieve Abstract Included",
    "abstract_excluded": "Sieve Abstract Excluded",
    "abstract_missing": "Missing Abstract",
    "batch_pending": "Sieve Batch Pending",
}
RAYYAN_EXCLUSION_LABELS = [
    "__EXR__not scholarly or not empirical",
    "__EXR__conference abstract",
    "__EXR__wrong population",
    "__EXR__not school-based placement context",
    "__EXR__motivation not central",
    "__EXR__motivation not placement-linked",
    "__EXR__not initial teacher education context",
]

# _______OPENAI_________
STUDY_OBJECTIVES = """
The objective of this review is to systematically identify, appraise, and synthesise global empirical research examining how school-based professional experience placements (e.g., practicum, internship, student teaching) influence pre-service teachers’ motivation within Initial Teacher Education programs, and to determine which placement features most strongly foster or hinder motivation.
"""  # noqa: E501

INCLUSION_HEADER = """
The following is an excerpt of 2 sets of criteria. A study is considered included if it meets all the inclusion criteria. If a study meets any of the exclusion criteria, it should be excluded. Here are the 2 sets of criteria:
"""  # noqa: E501

INCLUSION_CRITERIA = [
    "Participants must be pre-service teachers, teacher candidates, or student teachers enrolled in an Initial Teacher Education program at undergraduate or postgraduate level.",  # noqa: E501
    "The study must be situated in a generalisable school-based professional experience placement that forms part of Initial Teacher Education, such as practicum, teaching practice, internship, student teaching, field experience, or supervised school placement. Eligible settings include early childhood, primary/elementary, middle, and secondary/high school contexts, provided the placement involves authentic supervised engagement in a routine school or classroom setting and is not limited to international placement, TESOL/EFL/ESL, foreign-language-specific, or other highly specialised placement contexts",  # noqa: E501
    "The study must examine pre-service teacher motivation as a central construct in relation to professional experience placement. Motivation may include constructs such as autonomous or controlled motivation, intrinsic or extrinsic motivation, expectancy-value beliefs, achievement goals, interest, engagement, commitment, intention to teach, intention to remain in teaching, persistence, attrition, basic psychological need satisfaction or frustration, or self-efficacy only where it is explicitly framed as motivational or directly linked to motivational outcomes."  # noqa: E501
    "The study must be empirical research with original data collection and/or original data analysis, using qualitative, quantitative, or mixed-methods designs.",  # noqa: E501
]

EXCLUSION_CRITERIA = [
    "Studies that are non-empirical or not a research study, including editorials, opinion or commentary pieces, conceptual or theoretical papers without original data, protocols, book reviews, literature reviews without original analysis, or other items lacking original empirical analysis.",  # noqa: E501
    "Exclude conference abstracts or conference proceedings.",  # noqa: E501
    "Studies where the participants are not pre-service teachers in Initial Teacher Education, including studies focused only on in-service teachers, early career teachers, mentor teachers, teacher educators, school students, or general university students not enrolled in teacher education.",  # noqa: E501
    "Studies where the experience is not a school-based professional placement. Examples of exposures that should be excluded are campus-based simulation, coursework-only experiences, micro-teaching, peer teaching, role-play, laboratory-based teaching activities, international placements, TESOL/EFL/ESL or foreign-language-specific placements, subject- or domain-specific placement contexts that cannot reasonably generalise to teacher education placements more broadly, or other activities without authentic supervised engagement in a routine school or classroom placement.",  # noqa: E501
    "Studies where motivation is not a central construct. This includes studies that mention motivation only incidentally, treat motivation as background context only, or examine self-efficacy, confidence, preparedness, competence, attitudes, stress, wellbeing, identity, or perceptions without explicitly framing these as motivational constructs or linking them to motivational outcomes such as intention, persistence, engagement, commitment, retention, attrition, autonomous motivation, controlled motivation, or basic psychological needs.",  # noqa: E501
    "Studies where motivation is examined but is not explicitly linked to school-based professional experience placement. This includes studies focused on general academic motivation, motivation for coursework, motivation to enter teacher education, motivation to choose teaching as a career, or motivation unrelated to practicum, internship, student teaching, field experience, or supervised school placemen",  # noqa: E501
    "Studies that are not situated within Initial Teacher Education professional experience, including induction programs, early career teacher programs, in-service professional learning, teacher professional development, workplace training, or other contexts not forming part of formal pre-service teacher practicum, internship, student teaching, or supervised school placement requirements.",  # noqa: E501
]

FULLTEXT_SCREENING_INSTRUCTIONS = """
# Instructions
We now assess whether the paper should be included from the systematic review by evaluating it against each and every predefined inclusion and exclusion criterion. First, we will reflect on how we will decide whether a paper should be included or excluded. Then, we will think step by step for each criterion, giving reasons for why they are met or not met.
Follow the schema exactly:
- Use 1-based indices for criteria lists.
- If none apply, return an empty list [] for any list field.
- 'triggered_exclusion' and 'exclusion_reasons' must align in order and length.
- 'rationale' should be a short paragraph (3-6 sentences) and must not exceed 1000 characters."""  # noqa: E501

ABSTRACT_SCREENING_INSTRUCTIONS = """
# Instructions
We now assess whether the paper should be included in the systematic review by evaluating it against each and every predefined inclusion and exclusion criterion. First, we will reflect on how we will decide whether a paper should be included or excluded. Then, we will think step by step for each criterion, giving reasons for why they are met or not met.  Studies that may not fully align with the primary focus of our inclusion criteria but provide data or insights potentially relevant to our review deserve thoughtful consideration. Given the nature of abstracts as concise summaries of comprehensive research, some degree of interpretation is necessary.
Our aim should be to inclusively screen abstracts, ensuring broad coverage of pertinent studies while filtering out those that are clearly irrelevant. Only vote "exclude" if the paper warrants exclusion, and vote "include" if inclusion is advised. If there is any uncertainty, vote "include" so that the uncertainty can be addressed at the fulltext stage.
"""  # noqa: E501
