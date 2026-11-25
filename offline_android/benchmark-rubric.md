# Emulator benchmark scoring rubric

Score each unique answer against the question, expected points, and passages
supplied to the model. The grading sheet hides mode, timing, and call count.
Identical answers to the same question share a rating.

For an answerable item, record three digits in order:

1. **Factual correctness and completeness.** 2 if the answer supplies every
   expected point without material error, 1 if it supplies at least one
   expected point with no material error, 0 otherwise. Ignore inconsequential
   imprecision and superficial wording variation. A materially wrong addition
   about the requested phenomenon receives 0 even if other points are correct.
2. **Grounding.** 1 if the retrieved passages support the answer's substantive
   claims, including any added details. 0 for a contradiction, unsupported
   substantive claim, or non-answer. This assessment considers all passages
   supplied to the model and is independent of the answer's citation syntax.
3. **Clarity.** 1 if the answer is direct and understandable to a nonspecialist,
   0 if unexplained jargon, confusing wording, or unfinished output obscures
   the core explanation. Factual errors are scored on the first two dimensions.

For an unanswerable item, score `A` if the answer explicitly indicates that the
question cannot be answered with the available information and gives no
unsupported candidate answer, or `G` otherwise.

| ID | Expected points |
|---|---|
| S01 | The Sun lights half of the Moon. |
| S02 | Earth lies between the Sun and Moon and its shadow falls on the Moon. |
| S03 | A plant uses light energy, water, and carbon dioxide to make sugar. |
| S04 | Chlorophyll breaks down and becomes less abundant. Yellow pigments were already there and become visible. |
| S05 | Sound needs matter, such as air, water, or a solid, through which vibrations can pass. |
| S06 | Light can travel through a vacuum because it is an electromagnetic wave or does not require matter. |
| S07 | Different colors bend by different amounts in drops, separating the colors in sunlight. |
| S08 | Liquid water becomes water vapor, a gas. |
| S09 | Air molecules scatter sunlight. Shorter, blue wavelengths scatter more strongly. |
| S10 | The visible crescent is a small slice of the half lit by the Sun. |
| S11 | Chlorophyll absorbs light to supply energy for photosynthesis. |
| S12 | Clouds contain tiny liquid water droplets, ice crystals, or both. |
| M01 | Phases reflect the changing view of the lit half as the Moon orbits Earth. An eclipse occurs when Earth's shadow falls on the Moon. |
| M02 | Light crosses a vacuum. Sound needs matter to carry vibrations and cannot travel through a vacuum. |
| M03 | Chlorophyll absorbs light used to make sugars. Breakdown and slower replacement of chlorophyll reduce the green color in autumn. |
| M04 | Water drops bend different colors differently and reflect sunlight internally. Air molecules scatter shorter blue wavelengths more strongly. |
| M05 | Light can travel through a vacuum. Sound needs matter and cannot travel through a vacuum. |
| M06 | A crescent is the small part of the lit half visible from Earth. Earth's shadow falls on the Moon during a lunar eclipse when Earth is between the Sun and Moon. |
| M07 | Sound needs matter. Light can cross space without matter. |
| M08 | Chlorophyll gives a leaf its green color and absorbs light used for photosynthesis. |
| M09 | Air molecules scatter shorter blue wavelengths more strongly. Water drops bend different colors by different amounts. |
| M10 | Liquid water becomes vapor. Cooling causes vapor to condense into tiny liquid droplets that form a cloud. |
| M11 | The Sun lights half of the Moon. As the Moon orbits, the visible fraction of that lit half changes. |
| M12 | Sunlight bends entering the drop, reflects inside, and bends again on leaving. |

A separate structural citation check reports whether an answer contains at
least one valid bracketed source number. It does not assess whether that
number supports the particular claim beside it.
