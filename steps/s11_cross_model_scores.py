"""Step 11: the cross-model scores of MA, AI-MA, CSLIM, XRO and their mean (MMM) on the strong starts of the validation runs (Figure 2 (c)) and on
every October start of those runs."""
from enso2026 import cross_model

if __name__ == '__main__':
    print(cross_model.scores())
