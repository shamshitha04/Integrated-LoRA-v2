"""Regression tests for v2.1 `translate` data preparation & hygiene guards."""

from __future__ import annotations

import pytest

from scripts.data import prep_translate as pt


def test_normalized_digits_across_scripts():
    assert pt._normalized_digits("1990 and 2,500.5") == pt._normalized_digits("१९९० और 2500.5")
    assert pt._normalized_digits("34 tests in 20 years") == pt._normalized_digits("౩౪ పరీక్షలు ౨౦ సంవత్సరాలు")
    assert pt._normalized_digits("72 seats") != pt._normalized_digits("73 seats")


def test_stage1_rejects_audit_artifacts():
    # Mojibake
    assert pt._clean_pair("German criticsâ€™ prize.", "EN", "जर्मन आलोचकों का पुरस्कार।", "HI") is None
    # NPTEL slide markup & gloss triples
    assert pt._clean_pair("(Refer Slide Time: 07:58) Hello world.", "EN", "(संदर्भ स्लाइड समय: 07:58) नमस्ते।", "HI") is None
    assert pt._clean_pair("We study physics today.", "EN", "हम ((भौतिकी | फिजिक्स | physics)) पढ़ते हैं।", "HI") is None
    # Leaked ILCI POS tags
    assert pt._clean_pair("He went to school.", "EN", "वह स्कूल कहाV_VM जाताV_VAUX है।", "HI") is None
    # Leading comma/dash fragment
    assert pt._clean_pair(", when you access it?", "EN", "जब आप इसे एक्सेस करते हैं?", "HI") is None
    # Maithili / Marathi Devanagari guard
    assert pt._clean_pair("This is a festival.", "EN", "ई एकटा पर्व अछि।", "HI") is None
    # Cross-Indic script contamination
    assert pt._clean_pair("नमस्ते दोस्त।", "HI", "నమస్తే दोस्त.", "TE") is None
    # Short 2-word utterance accepted (MIN_WORDS=2), mismatched 2-word vs 10-word rejected
    assert pt._clean_pair("Not yet.", "EN", "अभी तक नहीं।", "HI") is not None
    assert pt._clean_pair("Complete it.", "EN", "గోళాకారం మరియు పరిణామంలో అండగ్రంథికి సమానంగా ఉంటుంది దీనిని పూర్తి చేయాలి.", "TE") is None


def test_moses_detokenizer_and_backticks():
    cleaned = pt._detokenize_and_clean("This is `` Pusa Basmati `` in ` India ` .", detokenize_moses=True)
    assert cleaned == 'This is "Pusa Basmati" in \'India\'.'
    assert "`" not in cleaned


def test_fatal_error_when_e5_missing(tmp_path):
    with pytest.raises(SystemExit, match="FATAL"):
        pt.E5Scorer(tmp_path / "does_not_exist")


def test_bpcc_revision_is_pinned():
    assert pt.BPCC_REVISION == "5bde309374f21c39e7c3d505f28ae11f58f2a220"


def test_translate_grpo_reward_gates():
    from scripts import train_grpo_translate as grpo_tr

    src = "In 2026, the committee met in Delhi."
    ref = "2026 में, समिति दिल्ली में मिली।"
    loop_pred = "समिति दिल्ली में मिली थी " * 6

    rewards = grpo_tr.translate_rlvr_reward(
        prompts=[None] * 7,
        completions=[
            "",
            "<document_data> leak",
            src,  # verbatim source copy
            "2026 లో కమిటీ ఢిల్లీలో సమావేశమైంది.",  # Telugu script when target is HI
            loop_pred,  # 5-gram loop
            "2025 में, समिति दिल्ली में मिली।",  # wrong digit
            ref,  # clean exact translation with matching digit
        ],
        src_lang=["EN"] * 7,
        tgt_lang=["HI"] * 7,
        source_text=[src] * 7,
        reference=[ref] * 7,
    )
    assert rewards[0] == -1.25
    assert rewards[1] == -1.25
    assert rewards[2] == -1.00
    assert rewards[3] == -1.00
    assert rewards[4] < -0.80
    assert rewards[6] > rewards[5] + 0.30
    assert rewards[6] > 1.0


def test_eval_translate_val_stratified_subset():
    from collections import Counter

    from scripts import eval_translate_val as ev

    rows = []
    for d in ("EN->HI", "HI->TE"):
        # Sorted with all bpcc_seed_latest before ilci (reproduces prior skew bug)
        for i in range(225):
            rows.append({"id": f"{d}_seed_{i}", "direction": d, "corpus": "bpcc_seed_latest"})
        for i in range(75):
            rows.append({"id": f"{d}_ilci_{i}", "direction": d, "corpus": "ilci"})

    subset = ev._stratified_subset(rows, max_per_direction=100)
    assert len(subset) == 200
    for d in ("EN->HI", "HI->TE"):
        d_rows = [r for r in subset if r["direction"] == d]
        assert len(d_rows) == 100
        assert Counter(r["corpus"] for r in d_rows) == {"bpcc_seed_latest": 75, "ilci": 25}
