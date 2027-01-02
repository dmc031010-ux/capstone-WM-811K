# SP-WNet v2 Fair Tournament Summary

| Model | Params | Active | Val Macro | Val Tuned | Test Argmax | Test Tuned | Val/Test S_F1 (Tuned S_F1) | Test S->n / n->S | Small(<1200) / Large |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unseen_product_baseline` | 130,961 | - | 0.8126 | 0.8366 | 0.8050 | 0.7884 | 0.6908 / 0.7183 (0.7203) | 31 / 24 | 0.7993 / 0.7904 |
| `unseen_product_blindspot_2ch` | 148,578 | - | 0.8389 | 0.8492 | 0.8027 | 0.7877 | 0.6745 / 0.7515 (0.7744) | 23 / 31 | 0.8169 / 0.7694 |
