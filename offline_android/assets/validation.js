"use strict";

const validationQuestions = [
    ["V01", "What does chlorophyll absorb in a green leaf?", "Chlorophyll absorbs light."],
    ["V02", "What part of the Moon does the Sun light?", "The Sun lights half of the Moon."],
    ["V03", "When moist air cools, what does water vapor condense into?", "It condenses into tiny liquid droplets."],
    ["V04", "Which materials can carry sound vibrations?", "Sound travels through matter such as air, water, or solids."],
    ["V05", "Which wavelengths of sunlight scatter more strongly in the air?", "Shorter wavelengths scatter more strongly."],
    ["V06", "Why do yellow pigments show up in autumn leaves?", "Chlorophyll breaks down or becomes less abundant. Yellow pigments already present become visible."],
    ["V07", "How does the Moon's orbit change its phases, and when does a lunar eclipse happen?", "The visible fraction of the sunlit half changes as the Moon orbits. A lunar eclipse occurs when Earth's shadow falls on the Moon."],
    ["V08", "Can light and sound both travel through a vacuum, and why?", "Light can travel through a vacuum. Sound needs matter to carry vibrations."],
    ["V09", "What does chlorophyll absorb during photosynthesis, and why do autumn leaves lose their green color?", "Chlorophyll absorbs light and gives leaves their green color. In autumn it breaks down or becomes less abundant."],
    ["V10", "What does sunlight do inside a water drop, and does it bend again on the way out?", "Light reflects inside a drop and bends again on the way out."],
    ["V11", "When liquid water evaporates and the moist air cools, what changes happen to the water?", "Liquid water turns into vapor. Cooling causes some of that vapor to condense into liquid droplets."],
    ["V12", "Why does a crescent Moon show only a small sliver, and what lights that sliver?", "The crescent is the small portion of the lit half visible from Earth. The Sun lights that half."],
    ["W01", "What is the Moon's diameter in kilometers?", null],
    ["W02", "How fast can sound travel through solid steel?", null],
    ["W03", "At what angle should I look for a rainbow?", null],
    ["W04", "Which species of tree loses chlorophyll first near my school?", null],
    ["W05", "How many liters of water are in the cloud over my school right now?", null],
    ["W06", "Does the Moon light Earth?", null],
    ["W07", "Who composed the opera The Magic Flute?", null],
    ["W08", "What year was the first chess championship?", null],
];

async function runValidation() {
    const saved = JSON.parse(Device.readBenchmark());
    const results = saved?.results ?? [];
    const done = new Set(results.map(row => `${row.id}:${row.mode}`));
    const save = (status, error) => Device.savePilot(JSON.stringify({ status, error, results }));
    get("explain").disabled = true;
    get("result").hidden = false;
    try {
        get("answer").textContent = "Warming up both local modes…";
        await explain("Why does the sky appear blue?", "quick");
        await explain("What causes a lunar eclipse?", "evidence");
        const questions = benchmarkOrder(validationQuestions, 327);
        for (const [index, [id, question, expected]] of questions.entries()) {
            const modes = index % 2 ? ["evidence", "quick"] : ["quick", "evidence"];
            for (const mode of modes) {
                if (done.has(`${id}:${mode}`)) continue;
                get("answer").textContent = `Validation ${index + 1} of ${questions.length} · ${mode}`;
                results.push({ id, expected, ...await explain(question, mode) });
                save("running");
            }
        }
        save("complete");
        get("answer").textContent = "Offline validation complete.";
    } catch (error) {
        save("error", error.message);
        get("answer").textContent = error.message;
    } finally {
        get("explain").disabled = false;
    }
}
