# Independent review of heading ambiguity and feedback cost

Read DeepSense-V2V.pdf first. The supplement includes prior experiments and ends with implementation details and the complete 28-policy comparison. These AI-generated discussion documents are for feedback. No author byline or publication status is implied.

The [evidence](https://github.com/moazzem-hossain-majumder/DeepSenseV2V/tree/master/results/feedback_v8) includes the training rule, block summaries and uncertainty replay. The choice and code were frozen in 33055d4 before re-evaluating previously examined recordings.

1. Does changing the heading estimator isolate a useful benchmarking failure? What can be inferred about actual orientation without inertial measurements?
2. Are the startup costs, observation ages and information used by each baseline comparable?
3. What conclusions survive the small block count, prior exploration and speed stratification?
4. Does the separate simulated subset comparison provide any additional evidence about candidate restriction?
5. Assess novelty, technical correctness and relevance to IEEE TVT independently. Identify decisive missing evidence and distinguish it from presentation issues.
