# BLOCK_0: May `encounter_id` be used once to stand for time?
**Status:** Solved
**What is blocked:** the direction "Hospital or period behind the way of recording". For 1.8% of patients (payer filled, admission source empty) about 40% of the expected `>30` are missing, while `<30` is about as common as expected. If these visits lie near the end of the data, later returns could not be seen and some NO labels are incomplete. If they come from one hospital, the patients or the hospital differ.
**What was tried:** comparing drugs, tests and diagnosis codes. They show a narrow group with its own habits, but no time order. The file has no date. `encounter_id` might increase with time, which we have not checked, but the project removes both ID columns before any script sees the data.
**What I need from you:** may one exploration use the order of `encounter_id`?
1. **Yes, for one exploration only (recommended).** Never as input of a model, never together with `patient_nbr`, and no patient is identified. It would tell the report whether some labels are incomplete.
2. **No.** The report then says that the cause cannot be settled.
**What I am doing meanwhile:** all other directions continue, including models that lose less on ways of recording they never saw.

**Your answer:** No. The user would not assume that the order of `encounter_id` stands for time (25 December 2026).
