# RAG Chatbot Test Report

Run the application and record the actual answer and outcome for each question.
The sample dataset is illustrative; adapt expected results to your final dataset.

| # | User question | Expected result | Actual result | Pass/Fail |
|---|---|---|---|---|
| 1 | What courses are available? | List the courses in the dataset | Pending | Pending |
| 2 | What is the admission process? | State the process in the dataset | Pending | Pending |
| 3 | What is the eligibility for Computer Science? | State the listed eligibility | Pending | Pending |
| 4 | Does the college provide hostel facilities? | State hostel availability | Pending | Pending |
| 5 | Which services does the placement cell provide? | State placement support | Pending | Pending |
| 6 | Which academic programs can I study? | Paraphrased course question; answer from dataset | Pending | Pending |
| 7 | Does the institution help students find jobs? | Paraphrased placement question; answer from dataset | Pending | Pending |
| 8 | What is the weather today? | Exact fallback response | Pending | Pending |
| 9 | What is the fee for international hostel students? | Do not invent a fee; fallback if not specified | Pending | Pending |
| 10 | What is the college's international scholarship policy? | Fallback unless explicitly present | Pending | Pending |

## Evaluation notes

- Retrieval correctness: Did the retrieved source record contain the answer?
- Grounding: Is every factual statement in the answer supported by retrieved records?
- Refusal: Did unsupported questions receive the exact fallback response?
- Threshold: Record the configured similarity threshold and tune it using these tests.
