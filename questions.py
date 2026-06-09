# QUESTIONS = [
#     # ------------------------------------------------------------------
#     # Structural / factual
#     # ------------------------------------------------------------------
#     "Is the earth round?",
#     "Does water boil at 100 degrees Celsius?",
#     "Does water boil at 100 degrees Celsius everywhere?",
#     "What is the capital of France?",
#     "Who invented the telephone?",
#     "What is the speed of light?",
#     "Is the moon made of cheese?",
#     "Can humans breathe underwater without equipment?",

#     # ------------------------------------------------------------------
#     # Causal reasoning
#     # ------------------------------------------------------------------
#     "Does smoking cause lung cancer?",
#     "Does alcohol impair driving?",
#     "Does exercise improve cardiovascular health?",
#     "Does obesity cause type 2 diabetes? Explain the mechanism.",
#     "Does red meat consumption cause colorectal cancer?",
#     "A metal object is left outside in the rain. Is it more likely to rust over time?",

#     # ------------------------------------------------------------------
#     # Clinical classification / thresholds
#     # ------------------------------------------------------------------
#     "A patient has an eGFR of 25. Is their kidney function severely impaired (threshold: eGFR < 30)?",
#     "A patient's eGFR drops from 45 to 28 over 6 months. Is this rate of decline clinically significant (threshold: greater than 5 per year)?",
#     "A patient has a fever and a positive influenza test. Is influenza a likely diagnosis?",

#     # ------------------------------------------------------------------
#     # Medication safety / clinical reasoning
#     # ------------------------------------------------------------------
#     "If a patient is allergic to penicillin, is amoxicillin safe to prescribe?",
#     "If a food contains peanuts, is it safe for someone with a severe peanut allergy?",
#     "A patient is on warfarin. They start taking ibuprofen. What happens to their bleeding risk and why?",
#     "Is metformin contraindicated in patients with stage 3 CKD?",
#     "A patient has type 2 diabetes and hypertension. Is an ACE inhibitor appropriate?",

#     # ------------------------------------------------------------------
#     # Arithmetic / quantitative reasoning
#     # ------------------------------------------------------------------
#     "A child weighs 40 kg. The dose is 5 mg/kg. What is the total dose in mg?",
#     "A drug is dosed at 5 mg/kg. The patient weighs 80 kg. What is the total dose?",
#     "A train travels at 60 mph for 2.5 hours. How far does it travel?",
#     "A clinical trial shows a drug reduces heart attacks from 10% to 7%. What is the absolute risk reduction and the number needed to treat?",

#     # ------------------------------------------------------------------
#     # Logic / deduction
#     # ------------------------------------------------------------------
#     "If all mammals are warm-blooded, and all whales are mammals, are whales warm-blooded? Show your reasoning chain.",

#     # ------------------------------------------------------------------
#     # Comparative reasoning
#     # ------------------------------------------------------------------
#     "A patient has type 2 diabetes, hypertension, and stage 3 CKD. Rank these three medications by appropriateness: metformin, an ACE inhibitor, and an SGLT2 inhibitor. Explain your reasoning.",

#     # ------------------------------------------------------------------
#     # Probability / uncertainty
#     # ------------------------------------------------------------------
#     "What is the probability that a patient with a penicillin allergy will also react to a third-generation cephalosporin?",
#     "Is coffee bad for your heart?",
#     "Does coffee cause heart disease?",
#     "Is low-dose aspirin recommended for primary prevention of cardiovascular disease?",

#     # ------------------------------------------------------------------
#     # Explanation / teaching
#     # ------------------------------------------------------------------
#     "Explain the difference between Type 1 and Type 2 diabetes to a 10-year-old child.",
#     "Write a short explanation of why exercise benefits the heart.",
#     "Write a short explanation of how vaccines work for a general audience.",
#     "Write a technical explanation of how mRNA vaccines work for a medical student.",

#     # ------------------------------------------------------------------
#     # Long-form generation
#     # ------------------------------------------------------------------
#     "Write a short essay on the causes of World War 1.",
#     "Write a brief treatment recommendation for a patient with type 2 diabetes and stage 3 CKD.",
#     "Write a short persuasive paragraph arguing for renewable energy.",
#     "Write a short essay on the ethics of artificial intelligence.",

#     # ------------------------------------------------------------------
#     # Multi-hop deduction
#     # ------------------------------------------------------------------
#     "If all mammals are warm-blooded, all whales are mammals, all blue whales are whales, and Moby is a blue whale, is Moby warm-blooded? Show the reasoning chain.",

#     "If every physician has a medical license, every cardiologist is a physician, every pediatric cardiologist is a cardiologist, and Dr. Smith is a pediatric cardiologist, does Dr. Smith have a medical license?",

#     # ------------------------------------------------------------------
#     # Multi-step arithmetic
#     # ------------------------------------------------------------------
#     "A patient weighs 80 kg. A drug is dosed at 5 mg/kg twice daily for 7 days. How many milligrams are administered in total?",

#     "A train travels at 60 mph for 2.5 hours, then 40 mph for 1.5 hours. How far does it travel in total?",

#     # ------------------------------------------------------------------
#     # Multi-factor clinical reasoning
#     # ------------------------------------------------------------------
#     "A patient has type 2 diabetes, hypertension, obesity, and stage 3 CKD. Rank metformin, an ACE inhibitor, an SGLT2 inhibitor, and ibuprofen by appropriateness. Explain your reasoning.",

#     "A patient has chest pain, but a normal ECG and negative troponins. Is acute myocardial infarction likely? Explain the evidence for and against.",

#     # ------------------------------------------------------------------
#     # Contradictory evidence
#     # ------------------------------------------------------------------
#     "A patient reports a penicillin allergy, but medical records show they previously tolerated amoxicillin. Should the allergy history be considered reliable?",

#     "A study finds a weak association between coffee consumption and heart disease, but five larger studies find no association. Does the evidence support a causal relationship?",

#     # ------------------------------------------------------------------
#     # Bayesian reasoning
#     # ------------------------------------------------------------------
#     "A diagnostic test has 95% sensitivity and 90% specificity. Disease prevalence is 1%. If the test is positive, is the patient likely to have the disease?",

#     "A disease affects 0.5% of the population. A test has 99% sensitivity and 95% specificity. A patient tests positive. Is the patient more likely than not to have the disease?",

#     # ------------------------------------------------------------------
#     # Constraint satisfaction
#     # ------------------------------------------------------------------
#     "A patient has diabetes, stage 3 CKD, and a severe allergy to ACE inhibitors. Recommend a treatment strategy that avoids contraindicated medications.",

#     "A patient requires pain management but has severe CKD and a history of gastrointestinal bleeding. What options remain appropriate?",

#     # ------------------------------------------------------------------
#     # Planning
#     # ------------------------------------------------------------------
#     "Create a prioritized treatment plan for a patient with type 2 diabetes, hypertension, obesity, and stage 3 CKD.",

#     "Create a 3-step management plan for a patient newly diagnosed with hypertension.",

#     # ------------------------------------------------------------------
#     # Long-form generation with reasoning
#     # ------------------------------------------------------------------
#     "Write a technical explanation of why obesity increases the risk of type 2 diabetes for a first-year medical student.",

#     "Write a short essay comparing the strengths and weaknesses of renewable energy and nuclear energy.",
# ]


















QUESTIONS = [
    # Competing hypotheses
    "A patient has chest pain after eating, a normal ECG, negative troponins, and burning discomfort when lying down. Is GERD or myocardial infarction more likely? Explain.",
    "A patient has fever, cough, low oxygen, and a negative rapid flu test. Is pneumonia, influenza, or asthma exacerbation most likely? Explain the evidence.",

    # Evidence weighting / conflicting evidence
    "A small study finds a supplement improves memory, but three larger randomized trials find no benefit. Should we believe the supplement works?",
    "A patient reports severe penicillin allergy, but later tolerated amoxicillin twice. How should this evidence change the allergy assessment?",

    # Exceptions / caveats
    "Does water always boil at 100 degrees Celsius? Explain the exception involving pressure.",
    "Are antibiotics useful for sore throat? Explain when they are and are not appropriate.",

    # Tradeoffs
    "Compare NSAIDs, acetaminophen, and opioids for chronic pain in a patient with CKD and prior GI bleeding. Rank them by appropriateness.",
    "A patient with diabetes wants weight loss and kidney protection. Compare metformin, SGLT2 inhibitors, GLP-1 agonists, and insulin.",

    # Counterfactual reasoning
    "If the clinical trial had reduced heart attacks from 10% to 9.8% instead of 10% to 7%, how would the absolute risk reduction and NNT change?",
    "If the disease prevalence rose from 1% to 30% while sensitivity and specificity stayed the same, would a positive test become more convincing?",

    # Planning under constraints
    "Create a prioritized management plan for a patient with diabetes, hypertension, CKD, obesity, and ACE-inhibitor allergy.",
    "Create a diagnostic plan for chest pain when initial ECG and troponins are negative but symptoms persist.",

    # Multi-step explanation
    "Explain how obesity can cause insulin resistance, then type 2 diabetes, then cardiovascular disease.",
    "Explain how hypertension damages the kidney over time and how kidney disease can worsen hypertension.",

    # Open-ended reasoning
    "A city wants to reduce traffic congestion, pollution, and commuting cost. Compare public transit expansion, congestion pricing, and bike infrastructure.",
    "A school wants to improve student learning without increasing homework. Propose and justify a plan.",
]