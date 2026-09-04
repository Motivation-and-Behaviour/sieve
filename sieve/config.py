# _______RAYYAN_________
RAYYAN_REVIEW_ID = 1881994
RAYYAN_LABELS = {
    "included": "Sieve Included",
    "excluded": "Sieve Excluded",
    "abstract_included": "Sieve Abstract Included",
    "abstract_excluded": "Sieve Abstract Excluded",
    "abstract_missing": "Missing Abstract",
    "batch_pending": "Sieve Batch Pending",
}
RAYYAN_EXCLUSION_LABELS = [
    "__EXR__wrong population",
    "__EXR__not original data",
    "__EXR__wrong study design",
    "__EXR__wrong outcome",
    "__EXR__wrong reporter",
    "__EXR__no control group",
    "__EXR__limited quotes",
]


# _______OPENAI_________
STUDY_OBJECTIVES = """
The objective of this review is to systematically identify and synthesise empirical intervention research evaluating approaches to improving student-teacher relationship quality, including evidence of effectiveness, moderators of intervention impact, and students' and teachers' perspectives on factors influencing intervention success. 
"""  # noqa: E501

INCLUSION_HEADER = """
The following is an excerpt of 2 sets of criteria. A study is considered included if it meets all the inclusion criteria. If a study meets any of the exclusion criteria, it should be excluded. 

When applying the predefined inclusion and exclusion criteria, we must also attend carefully to variations in terminology. Different studies may use slightly different word pairings to refer to the relationship between a teacher and a school student (e.g., student-teacher, teacher-student, teacher-child, teacher-pupil, student-instructor). These terms should be treated as interchangeable for the purposes of classification. Minor differences in punctuation (e.g., hyphen, en dash, or space) or word order should not influence our classification decisions.

Terms such as 'relationship quality,' 'closeness,' 'conflict,' 'dependency,' 'teacher support,' and 'attachment to teacher' may also indicate aspects of student-teacher relationship quality. These terms should be interpreted in context when evaluating whether the study meets the outcome-related inclusion criteria.

Here are the 2 sets of criteria:
"""  # noqa: E501

INCLUSION_CRITERIA = [
    "The focus population must include primary or secondary school students and/or teachers.",  # noqa: E501
    "The study must be conducted in a formal education setting (i.e., in a school rather than in the general community).",  # noqa: E501
    "Studies must present original data (i.e., quantitative, qualitative, or mixed-methods studies will be included).",  # noqa: E501
    "Studies must include an intervention (or intervention component) that aims to improve student-teacher relationships or relationship quality. This includes interventions whose primary stated focus may not be the student–teacher relationship but that include a component explicitly targeting relational processes between students and teachers (e.g., improving closeness, reducing conflict, enhancing teacher responsiveness to students). An explicitly named relational component (e.g., 'improving closeness,' 'reducing conflict,' 'check-ins with students,' 'collaborative problem solving') is sufficient for inclusion on this criterion, even if it is not the intervention's primary aim.",  # noqa: E501
    "Studies must either include a valid quantitative measure of student-teacher relationship quality OR a qualitatively assessed definition of student-teacher relationship quality. This includes clearly operationalised quantitative or qualitative assessments of student-teacher relationships (e.g., closeness, conflict, or overall relationship quality), measured using established scales or study-specific instruments.",  # noqa: E501
    "Student-teacher relationship quality must be reported by students, teachers, or an observer of student-teacher interactions.",  # noqa: E501
    "Quantitative studies must include an intervention group and control group (or comparison group that does not involve the STR-related component of the intervention group).",  # noqa: E501
    "Qualitative studies must include at least three relevant quotes related to student-teacher relationship quality. This refers to at least three verbatim excerpts across the study that explicitly reference student-teacher relational quality (e.g., closeness, conflict, overall relationship quality), rather than solely thematic summaries without supporting quotations.",  # noqa: E501
]

EXCLUSION_CRITERIA = [
    "Research conducted in pre-primary (e.g., preschool) or post-secondary (e.g., university) educational settings.",  # noqa: E501
    "Studies that do not present original data (e.g., reviews, meta-analyses).",  # noqa: E501
    "Studies that do not include an intervention (i.e., correlational, descriptive, theoretical, or observational studies without an intervention component). Also exclude if an intervention is present but does not itself target student-teacher relationship (STR) quality as a stated goal or use student-teacher relationships in the intervention's theory of change. For interventions that are not explicitly framed as STR interventions (i.e., relationship quality is not the intervention's headline or primary stated aim), only conclude that the intervention does not target STR quality if the program's own stated aims, materials, or theory of change do not name a relational/STR-related goal anywhere. A plausible or hoped-for downstream benefit to STRs is not sufficient grounds for inclusion.",  # noqa: E501
    "Studies that do not examine the variable of interest of student-teacher relationship quality. An intervention with an explicit STR-related goal must be present, but STR quality is not validly assessed as an outcome measure.",  # noqa: E501
    "Studies in which student-teacher relationship quality is not reported by students, teachers, or an observer (e.g., reported only by parents or administrative records).",  # noqa: E501
    "Quantitative studies that do not include a control group, or that only compare alternative interventions (i.e., both groups receive interventions that target STR quality) instead of against a control group. This includes single-group pre-post designs without a comparison group.",  # noqa: E501
    "Qualitative studies with fewer than three quotes addressing student-teacher relationship quality.",  # noqa: E501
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

When reasoning about each criterion, use three states: met, not met, or unclear from abstract. Exclude only when a criterion is clearly not met based on explicit abstract evidence — if a criterion is unclear or omitted, treat it as uncertain and vote "include". Before voting "exclude", ask: am I excluding because of explicit evidence in the abstract, or because something is simply not mentioned? If the reason is only that the abstract is missing detail, vote "include".

This applies particularly to three criteria where abstracts routinely omit relevant detail:
* Intervention goal: vote "include" if the abstract describes or implies a relational goal between students and teachers (e.g., improving closeness, reducing conflict, enhancing teacher responsiveness to students). Note that the intervention does not need to be primarily focused on the STR — it is sufficient for a relational component to be explicitly described or implied as part of the intervention's goals. Only vote "exclude" if the abstract makes clear there is no relational focus whatsoever.
* STR outcome: vote "include" unless the abstract explicitly confirms STR quality was not measured.
* Control group: vote "include" unless the abstract explicitly describes a single-group design or confirms all groups received the STR component. This criterion does not apply to qualitative studies.
"""  # noqa: E501
