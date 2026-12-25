# Limitations and next steps

## Limitations

- **The missed-bug link was built into the data.** The result shows that the pipeline can find such a link, not that real services have one. A [check on public app reviews and GitHub issues](real_data_study.md) did not support its timing: reviews did not come before the issue more often than chance, neither in 51 hand-labeled matches nor in a second check on 494 reviews without labels.
- "QA + VOC beats QA-only" does not by itself mean that VOC warned of bugs. Here VOC also carried launch-phase information that the QA model did not fully capture. These are differences in prediction, not causal effects. A control group and a strong QA baseline are both needed.
- **Predictive, not causal.** Every comparison shows how much information VOC adds to a prediction. None shows that one thing causes another.
- **Synthetic data.** The generator's assumptions (how VOC relates to defects, noise levels, text patterns) determine the results. The controls show what this pipeline can and cannot detect under those assumptions. They are not evidence about real services.
- **Low statistical power at the base size.** Seed-to-seed spread is often as large as the effects being compared. E5 measures this directly.
- **More data in E5 means more independent products of the same kind.** All worlds share risk levels, change rates, launch strength and launch dates. E11 varies all but the launch dates: the missed-bug effect holds, but the full QA baseline no longer removes the placebo gain completely. A longer history of one product would add correlated rows and probably needs more of them.
- **E6 depends on assumed numbers,** and E6b shows how strongly. Issues are also filed on schedule whether or not anyone complained, while in reality an inquiry often triggers the filing.
- **E5, E6 and E8–E12 skip the text classifiers.** Bugs and tasks carry their true feature, and inquiries the correct support category. With predicted labels the effect is smaller (see E1; E8b, E9b and E12b repeat the main comparisons with predicted labels).
- **The VOC text is still generated.** It mixes templates with paraphrases, typos and ambiguity, but real inquiries are longer, multilingual and more varied. No LLM was used to generate text.
- **Uniform label noise.** Real tagging errors are systematic (for example, payment defects tagged as refund requests). Systematic noise would likely hurt more than E2 shows.
- **The risk of a newly launched region is still understated** (E12c): with the new default 21% predicted against 27% observed in R4, and 30% against 46% in its first two months. Do not compare probabilities between new and established regions. Treat a new region as high risk by rule for at least its first two months.
- **Test order D depends on an assumed detection chance** (70%). It is robust from 35% to 100%, but if real tests catch far fewer bugs, a lower value is better (E4b). The detection chance of real tests is not known.
- **Region tags.** The QA side uses the "untagged = home region" assumption. The sensitivity run shows that this does not change the VOC conclusion here.
- **Bug titles share the test cases' wording.** Feature classification, coverage-gap detection and everything built on them would do worse on differently worded reports. E7 measures this only with hand-written synonyms and Korean.
- **One embedding model and one tuned model family.** A larger embedding model, or tuning every model, could change RQ3 and RQ4.
- **Bug subtopics are random within a feature** in this data. Real bugs cluster, so real test history could say more about where to test.
- **Prioritization** assumes every test run has the same, independent 35% chance of catching a bug. Real tests differ, and repeated runs of similar tests tend to miss the same bugs. All TCs are treated as equally long.
- **Every experiment except E10 assumes that customers report a problem on the day it occurs.** E10 shows that a realistic lag shrinks the missed-bug effect. The lags (5 and 20 days), the share of recorded links and their being free of errors are assumptions.
- **The full QA baseline (E8) is fair only within this data.** Its launch phase uses the generator's own steps. E9 shows that the main result also holds with other definitions, but the true launch effect has only one shape in this data. Planned work for the next month, code changes and tester effort do not exist in the data.
- **Detection counts are slightly optimistic.** The bootstrap within a dataset does not refit the models, so its intervals are about 10% too narrow on average (E11). Effect sizes and their "±" are not affected.

## Next steps

- **Look at inquiries that QA could not reproduce.** If reproduced problems are filed right away, their information is already in the tracker. Inquiries closed as "not reproduced" may still contain real bugs, for example ones that appear only on some devices or accounts. The open question is how many of them are filed as issues later. Nothing here tests this. Such a count would be a lower bound, because bugs that are never filed stay invisible.
- **Check company data for the missed-bug link.** Public data did not confirm it, but reviews are not inquiries. The question stays the same: how often does an inquiry come before the issue is filed, and by how long? This needs the receipt date, the issue key and the filing date of each inquiry, and the occurrence date if it is asked for. E6b suggests that VOC adds little if the typical delay is under two weeks.
- **Use the full QA baseline (E8) by default, with tuned regularization.** Feature set A stays as it is, so that E1 remains comparable.
- **Estimate the detection chance of real tests,** for example by running them on a build with known bugs, and set `plan_p` to it.
- **Fewer, pre-registered VOC features** (for example, defect count and growth only) to reduce variance in small data. The feature set must be fixed before looking at test results.
- **Systematic label noise** and real-world-like VOC: longer, multilingual inquiries, with any generator documented and never presented as real data.
- **Strengthen the public-data check:** new reviews, with the corrected comparison fixed in advance and a second person labeling part of them. The [first round](real_data_study.md#result) had 51 matches, too few to settle whether issues usually come first. Resampling it suggests that 480 to 600 new reviews would narrow the interval from ±0.16 to about ±0.10. A [second check without labels](real_data_study.md#second-check-without-labels) already makes a strong tendency of reviews to come first unlikely, so company data is worth more than a larger sample of the same apps.
- **Optional:** a dashboard for risk, priority and coverage gaps.
