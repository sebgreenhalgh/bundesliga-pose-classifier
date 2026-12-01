# Historical results and publication audit

The competition notebooks are source archives. Use the maintained command-line tools for new experiments. The four historical notebooks retain their code and Markdown cells, with execution outputs, attachments, personal paths from outputs, and runtime metadata removed. The fifth notebook plots the seven-epoch training history from a local JSON file. [Results notebook](../notebooks/results.ipynb) · [Aggregate history](history/local_training_history.json)

## What the original records show

| Original evidence checked during recovery | What can be established |
|---|---|
| Training notebook history | Validation accuracy reached 0.9024 at epoch 6. The saved preprocessing cell selected RGB and depth and disabled the segmentation mask. |
| Evaluation notebook metric output | This run retrained a model and logged 0.8171 validation accuracy and 0.8209 weighted F1. A later cell raised a name error. Its result cannot serve as an independent evaluation of the training notebook’s checkpoint. |
| Saved local history, seven epochs | The largest validation categorical accuracy was approximately 0.2683 at epoch 6. Validation top-three accuracy at that epoch was approximately 0.5610. The JSON contains metrics by epoch. |

The available records do not identify an official leaderboard result or establish an independent accuracy figure for the recovered player-disjoint pipeline. The automated tests verify behavior using generated images. An accuracy estimate suitable for comparing models requires independently licensed labeled images, a documented player split and the corresponding checkpoint. [Training notebook](../notebooks/full_training_pipeline.ipynb) · [Evaluation notebook](../notebooks/model_evaluation.ipynb)

## Contents of the publication branch

The branch follows the team’s main development history. Each historical snapshot was filtered before publication. Contributor names, timestamps and parent relationships are retained, and commit metadata uses GitHub’s privacy addresses. The original source history and personal working records were preserved separately.

The published files consist of software, tests, class labels, aggregate training curves, documentation, output-free notebooks and license texts. Private photographs and derivatives, validation arrays, per-player split records, model weights, training logs, office documents, presentation material, archives and recovery backups are excluded throughout the published history. The competition organizers restricted use of the event photographs to participation and required deletion of copies after the challenge. [DFL challenge terms, section 2](https://www.bundesliga.com/de/bundesliga/news/zusatzliche-teilnahmebedingungen-fur-die-dfl-challenges-im-rahmen-des-bundesliga-hackathon-31084)

The team’s original MIT license covers its software. Section 4 of the DFL terms describes a non-exclusive grant by finalists to the DFL. Upstream licenses for code and model weights are identified separately. [Team license](../LICENSE) · [Third-party notices](../THIRD_PARTY_NOTICES.md) · [DFL challenge terms, section 4](https://www.bundesliga.com/de/bundesliga/news/zusatzliche-teilnahmebedingungen-fur-die-dfl-challenges-im-rahmen-des-bundesliga-hackathon-31084)
