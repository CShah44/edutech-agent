"use strict";

const benchmarkQuestions = [
    ["S01", "What part of the Moon does the Sun light during ordinary Moon phases?", [1]],
    ["S02", "What causes a lunar eclipse?", [2]],
    ["S03", "What does a plant use to make sugar during photosynthesis?", [3]],
    ["S04", "Why do yellow pigments become visible in a leaf in autumn?", [4]],
    ["S05", "What does a sound wave need to travel?", [5]],
    ["S06", "Can light travel through a vacuum? Explain briefly.", [6]],
    ["S07", "Why does a rainbow contain several colors?", [7]],
    ["S08", "What happens to water during evaporation?", [8]],
    ["S09", "Why does the sky look blue on a clear day?", [9]],
    ["S10", "What part of the sunlit Moon is visible as a crescent?", [1]],
    ["S11", "What is chlorophyll's job during photosynthesis?", [3]],
    ["S12", "What are clouds made of?", [8]],
    ["M01", "What is the difference between an ordinary Moon phase and a lunar eclipse?", [1, 2]],
    ["M02", "Why can sunlight cross the vacuum of space but sound cannot?", [5, 6]],
    ["M03", "How does chlorophyll help a leaf make sugar, and why does the leaf lose its green color in autumn?", [3, 4]],
    ["M04", "How does a water drop make a rainbow, and how does the air make the sky blue?", [7, 9]],
    ["M05", "How are light and sound different when they cross a vacuum?", [5, 6]],
    ["M06", "Why can we see a crescent Moon, and when does Earth's shadow actually fall on the Moon?", [1, 2]],
    ["M07", "How are sound and light different in what they need to travel through space?", [5, 6]],
    ["M08", "Why does a leaf look green, and how is chlorophyll involved in photosynthesis?", [3, 4]],
    ["M09", "Why can the sky look blue on a clear day but show the many colors of a rainbow after rain?", [7, 9]],
    ["M10", "How does water evaporate and then form the droplets in a cloud?", [8]],
    ["M11", "How do sunlight and an orbit together explain changing Moon phases?", [1]],
    ["M12", "What happens to sunlight when it enters a water drop and when it leaves the drop in a rainbow?", [7]],
    ["U01", "Who wrote Pride and Prejudice?", []],
    ["U02", "What was the first Olympic host city?", []],
    ["U03", "How does a piano pedal work?", []],
    ["U04", "What is the exact distance from the Moon to Earth today?", []],
    ["U05", "At exactly what temperature does sound travel at 350 meters per second in air?", []],
    ["U06", "What is the exact mass of all the water in the largest cloud on Earth right now?", []],
];

function benchmarkOrder(items, seed) {
    let state = seed >>> 0;
    const order = [...items];
    for (let i = order.length - 1; i > 0; i--) {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        const j = state % (i + 1);
        [order[i], order[j]] = [order[j], order[i]];
    }
    return order;
}

async function runBenchmark() {
    const previous = JSON.parse(Device.readBenchmark());
    const results = previous?.results ?? [];
    const completed = new Set(results.map(row => `${row.id}:${row.mode}`));
    const save = (status, error) => Device.savePilot(JSON.stringify({ status, error, results }));
    get("explain").disabled = true;
    get("result").hidden = false;
    try {
        get("answer").textContent = "Warming up the local model…";
        await explain("Why does the sky appear blue?", "quick");
        const items = benchmarkOrder(benchmarkQuestions, 191);
        for (const [index, [id, question, expectedSources]] of items.entries()) {
            const modes = ["quick", "adaptive", "full"];
            if (shouldPlan(question)) modes.push("revision");
            for (const mode of benchmarkOrder(modes, 191 + index)) {
                if (completed.has(`${id}:${mode}`)) continue;
                get("answer").textContent = `Benchmark: ${index + 1} of ${items.length} · ${mode}`;
                results.push({ id, expectedSources, ...await explain(question, mode) });
                save("running");
            }
        }
        save("complete");
        get("answer").textContent = "Offline benchmark complete.";
    } catch (error) {
        save("error", error.message);
        get("answer").textContent = error.message;
    } finally {
        get("explain").disabled = false;
    }
}
