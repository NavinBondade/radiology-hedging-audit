import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prep_reports import one  # noqa: E402

# state codes: 0 absent, 1 negated, 2 affirmed, 3 hedged-probable, 4 hedged-possible; order: pneumonia, effusion, pneumothorax, edema


def st(text):
    return one(text)[:4]


def test_basic_states():
    assert st("There is a right pleural effusion.")[1] == 2
    assert st("No pneumothorax.")[2] == 1
    assert st("Findings likely represent pneumonia.")[0] == 3
    assert st("Cannot exclude small effusion.")[1] == 4
    assert st("Heart size normal.") == [0, 0, 0, 0]


def test_hedge_beats_affirm_and_negation_beats_nothing():
    assert st("Possible pneumonia.")[0] == 4
    assert st("No evidence of pneumonia.")[0] == 1


def test_affirmed_wins_over_negated_in_other_sentence():
    assert st("No pneumothorax. Small effusion.")[1] == 2
    assert st("No effusion. Large effusion on the left.")[1] == 2
