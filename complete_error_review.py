from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "error_analysis"

review = pd.read_csv(
    OUTPUT / "error_review_20.csv",
    dtype={"id": str}
)

analysis = {
    "1045383725326905216": (
        "Limited Dialect Cues",
        "The sentence discusses football using widely shared Arabic vocabulary. "
        "It contains few distinctive Iraqi dialect features."
    ),

    "1171403510862229504": (
        "Limited Dialect Cues",
        "The short congratulatory message contains elongated words and emojis "
        "but lacks distinctive Sudanese linguistic features."
    ),

    "1081729723175194624": (
        "Limited Dialect Cues",
        "Common conversational expressions such as طيب and ماشي "
        "are used across Egyptian and Levantine dialects."
    ),

    "779803929882292224": (
        "Regional Dialect Overlap",
        "Jordanian and Palestinian dialects share expressions such as بعرف. "
        "Their lexical similarity makes classification difficult."
    ),

    "1111898129345990784": (
        "Regional Dialect Overlap",
        "Expressions such as الحين and اجل contain Gulf-associated "
        "features that may contribute to the Saudi prediction."
    ),

    "1175663345313169408": (
        "Regional Dialect Overlap",
        "Bahraini and Omani dialects share Gulf Arabic expressions "
        "such as لحد الحين and ولا شي."
    ),

    "948993640344489984": (
        "Named Entity and Topic Bias",
        "The explicit mention of Tunisia may have influenced the Tunisian "
        "prediction despite the Saudi ground-truth label."
    ),

    "951528066127409152": (
        "Limited Dialect Cues",
        "The football discussion uses widely understood Arabic vocabulary "
        "without sufficiently distinctive Omani dialect markers."
    ),

    "1025889649124953984": (
        "Mixed or Conflicting Dialect Cues",
        "The expression عشان and the discussion of Egypt may suggest "
        "Egyptian Arabic despite the Bahraini ground-truth label."
    ),

    "923097808185511936": (
        "Named Entity and Topic Bias",
        "The reference to Iraqi singer Kadim Al Sahir may have influenced "
        "the Iraqi prediction rather than the Jordanian dialect features."
    ),

    "1091342258497093632": (
        "Named Entity and Topic Bias",
        "The term عنابي is associated with the Qatari national football team "
        "and may have contributed to the Qatar prediction."
    ),

    "766931014006501376": (
        "Code-Switching",
        "The message combines French, Arabic and English. "
        "French-Arabic code-switching occurs in both Tunisian and Moroccan contexts."
    ),

    "934729477078355968": (
        "Limited Dialect Cues",
        "The message is written largely in Modern Standard Arabic "
        "and contains no strong Lebanese dialect indicators."
    ),

    "860614795422298112": (
        "Mixed or Conflicting Dialect Cues",
        "The sentence combines formal Arabic with colloquial negation. "
        "The available features do not clearly support the Saudi prediction."
    ),

    "1133532848336588800": (
        "Limited Dialect Cues",
        "The short polite expression uses standard and widely shared Arabic "
        "vocabulary, making the Libyan dialect difficult to distinguish."
    ),

    "1096742431909970048": (
        "Poetry and Non-Conversational Text",
        "The poetic text contains Gulf-associated vocabulary and stylized spelling "
        "that differ from ordinary Jordanian conversational language."
    ),

    "1155868682364604416": (
        "Mixed or Conflicting Dialect Cues",
        "The sentence contains broadly shared colloquial expressions and "
        "Levantine-compatible wording. Distinctive Moroccan evidence is limited."
    ),

    "1099044780699463552": (
        "Named Entity and Topic Bias",
        "The explicit reference to an Emirati club may have influenced "
        "the UAE prediction despite the Egyptian ground-truth label."
    ),

    "966735548617494400": (
        "Poetry and Non-Conversational Text",
        "The poetic structure and expressions such as تبغى contain "
        "features shared across Arabian Peninsula dialects."
    ),

    "993398001237348352": (
        "Regional Dialect Overlap",
        "Expressions such as تشوفني and انتو occur across multiple Arabic "
        "dialects and provide limited country-specific evidence."
    )
}

# Verify that all 20 examples have explanations
assert len(review) == 20
assert review["id"].is_unique
assert set(review["id"]) == set(analysis)

# Add error categories and explanations
review["error_type"] = review["id"].map(
    lambda x: analysis[x][0]
)

review["explanation"] = review["id"].map(
    lambda x: analysis[x][1]
)

assert review["error_type"].notna().all()
assert review["explanation"].notna().all()
assert (review["dialect"] != review["predicted"]).all()

# Group examples by error category
review = review.sort_values(
    "error_type"
).reset_index(drop=True)

# Save completed error analysis
review.to_csv(
    OUTPUT / "error_review_20_completed.csv",
    index=False,
    encoding="utf-8-sig"
)

# Generate category summary
summary = (
    review["error_type"]
    .value_counts()
    .rename_axis("error_type")
    .reset_index(name="count")
)

summary["percentage"] = (
    summary["count"] / len(review) * 100
)

summary.to_csv(
    OUTPUT / "error_category_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nERROR ANALYSIS COMPLETED")
print("=" * 60)
print("Analyzed examples:", len(review))
print("\nError category distribution:")
print(summary.to_string(index=False))
print("\nFiles saved successfully.")