"use strict";

const corpus = [
    { id: 1, title: "Why the Moon has phases", terms: ["moon", "crescent", "phase", "shape"],
      text: "The Sun lights half of the Moon. As the Moon orbits Earth, we see different amounts of its lit half. A crescent is the small sliver of the lit half that is visible from Earth." },
    { id: 2, title: "Earth’s shadow and lunar eclipses", terms: ["moon", "shadow", "eclipse"],
      text: "Earth's shadow falls on the Moon during a lunar eclipse, when Earth is between the Sun and Moon and all three line up closely. Ordinary Moon phases are caused by our changing view of the sunlit half." },
    { id: 3, title: "How plants make sugar", terms: ["plant", "sugar", "leaf", "photosynthesis", "sunlight"],
      text: "Plants use energy from light to make sugars from water and carbon dioxide. In green leaves, chlorophyll absorbs light. This process is called photosynthesis and releases oxygen." },
    { id: 4, title: "Why leaves change color", terms: ["leaf", "plant", "autumn", "color", "green"],
      text: "Chlorophyll gives leaves their green color. In many trees, chlorophyll breaks down in autumn and is replaced more slowly. Yellow and orange pigments already present in the leaf can then become visible." },
    { id: 5, title: "What sound travels through", terms: ["sound", "hear", "space", "vacuum", "air", "vibration"],
      text: "Sound is a vibration that travels through matter such as air, water, or solid material. In a vacuum there is too little matter for ordinary sound waves to travel. Space is close to a vacuum." },
    { id: 6, title: "How light travels", terms: ["light", "space", "vacuum", "sunlight"],
      text: "Light is an electromagnetic wave. It can travel through a vacuum. Light from the Sun crosses space before reaching Earth." },
    { id: 7, title: "How a rainbow forms", terms: ["rainbow", "sunlight", "rain", "drop", "color"],
      text: "Sunlight bends as it enters a water drop, reflects inside it, and bends again on the way out. Different colors bend by different amounts. Many drops send different colors toward an observer, forming a rainbow." },
    { id: 8, title: "Evaporation and condensation", terms: ["evaporate", "cloud", "water", "rain", "vapor", "condense"],
      text: "Water can evaporate from a liquid into an invisible gas called water vapor. When moist air cools enough, some vapor condenses into tiny liquid droplets. Clouds consist of tiny droplets, ice crystals, or both." },
    { id: 9, title: "Why the sky looks blue", terms: ["sky", "blue", "scattering", "sunlight"],
      text: "Air molecules scatter sunlight. They scatter shorter visible wavelengths more strongly than longer ones. Scattered light makes the sky appear blue in many directions on a clear day." },
];
const examples = [
    { label: "Moon phases", question: "Why does the Moon change shape?" },
    { label: "Sound in space", question: "Why can we see sunlight in space but not hear sound?" },
    { label: "Rainbows", question: "How does a rainbow get its colors?" },
];

const modeHelp = {
    evidence: "Shows sentences selected from the bundled sources.",
    quick: "One pass using the closest local sources.",
    adaptive: "Adds a planning step for comparison and multi-part questions.",
    full: "Runs question analysis, fact extraction, reasoning, synthesis, and explanation.",
};

const noEvidence = "The science passages on this phone do not cover that question well enough.";
const finalInstruction = "Answer in 45–70 words using everyday language. Use only the supplied sources for facts. Cite factual statements with the source number in square brackets. If the sources lack the answer, say so. Return one short paragraph.";

function retrieve(question) {
    const words = new Set((question.toLowerCase().match(/[a-z]+/g) || []).map(word =>
        ["leaves", "leaf"].includes(word) ? "leaf" : word.replace(/s$/, "")));
    return corpus.map(passage => ({
        passage,
        score: passage.terms.filter(term => words.has(term)).length,
    })).filter(hit => hit.score > 0)
      .sort((a, b) => b.score - a.score || a.passage.id - b.passage.id)
      .slice(0, 3).map(hit => hit.passage);
}

const pendingCalls = new Map();
let nextRequest = 0;

function receiveCompletion(id, payload) {
    pendingCalls.get(id)?.(payload);
    pendingCalls.delete(id);
}

async function callModel(prompt, cap, responseFormat) {
    const request = JSON.stringify({
        model: "local", messages: [{ role: "user", content: prompt }],
        temperature: 0, seed: 191, max_tokens: cap, stream: false,
        ...(responseFormat && { response_format: responseFormat }),
    });
    const id = ++nextRequest;
    const payload = await new Promise((resolve, reject) => {
        pendingCalls.set(id, resolve);
        try {
            Device.complete(id, request);
        } catch (error) {
            pendingCalls.delete(id);
            reject(error);
        }
    });
    const response = JSON.parse(payload);
    const text = response.choices?.[0]?.message?.content?.trim();
    if (!text) throw new Error(response.error || "The local model returned no explanation.");
    return {
        text, input: response.usage?.prompt_tokens ?? null,
        output: response.usage?.completion_tokens ?? null,
        stop: response.choices[0].finish_reason,
    };
}

function shouldPlan(question) {
    return /\b(but|compare|versus|difference|both|and)\b/i.test(question);
}

async function explain(question, mode, onStage = () => {}) {
    if (mode === "evidence") return explainFromSources(question, onStage);
    const started = performance.now();
    const calls = [];
    const sources = retrieve(question);
    const citations = sources.map(passage => `[${passage.id}] ${passage.text}`).join("\n");
    const context = `Question: ${question}\n\nLocal sources:\n${citations}`;
    async function run(role, instruction, notes = "", cap = 88) {
        onStage(role);
        const begin = performance.now();
        const result = await callModel(`${instruction}\n\n${context}\n${notes}`, cap);
        calls.push({ role, milliseconds: Math.round(performance.now() - begin),
                     input: result.input, output: result.output, stop: result.stop });
        return result.text;
    }

    let answer = noEvidence;
    if (sources.length > 0) {
        let notes = "";
        if (mode === "full") {
            const breakdown = await run("Question analysis", "Identify the main question and any subquestions. Keep it brief.");
            const facts = await run("Fact extraction", "Extract the facts that answer the question. Give their bracketed source numbers.",
                                    `Subquestions: ${breakdown}`);
            const reasoning = await run("Reasoning", "Explain the mechanism in two short notes. Use only supplied sources.",
                                        `Subquestions: ${breakdown}\nFacts: ${facts}`);
            notes = await run("Synthesis", "Combine the facts and reasoning into brief cited notes. Flag any missing evidence.",
                              `Facts: ${facts}\nReasoning: ${reasoning}`);
        } else if (mode === "adaptive" && shouldPlan(question)) {
            notes = await run("Planning", "Plan a short explanation that addresses each part. Name the supporting source numbers.");
        } else if (mode === "revision") {
            notes = await run("Drafting", finalInstruction);
        }
        const handoff = mode === "revision" ? "Check this draft against the sources and revise it" :
            "Check these notes against the sources";
        answer = await run("Writing", finalInstruction, notes ? `${handoff}: ${notes}` : "", 160);
    }
    return { question, mode, answer, sources: sources.map(passage => passage.id),
             milliseconds: Math.round(performance.now() - started), calls };
}

const get = id => document.getElementById(id);
let activeMode = "evidence";
let busy = false;
const modeButtons = [...document.querySelectorAll(".mode")];
function setMode(mode) {
    activeMode = mode;
    get("mode-help").textContent = modeHelp[mode];
    modeButtons.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.mode === mode)));
}
modeButtons.forEach(button => button.addEventListener("click", () => setMode(button.dataset.mode)));
setMode(activeMode);

for (const example of examples) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chip";
    button.textContent = example.label;
    button.addEventListener("click", () => { get("question").value = example.question; });
    get("examples").append(button);
}

async function showAnswer(question, mode) {
    if (busy) return;
    busy = true;
    get("explain").disabled = true;
    get("result").hidden = false;
    get("timing").textContent = "";
    get("sources").hidden = true;
    get("sources").open = false;
    get("answer").textContent = "Checking local sources…";
    try {
        const result = await explain(question, mode, stage => {
            get("answer").textContent = `${stage}…`;
        });
        get("answer").textContent = result.answer;
        get("timing").textContent = `${(result.milliseconds / 1000).toFixed(1)} s · ${result.calls.length} model calls`;
        get("passages").replaceChildren();
        for (const id of result.sources) {
            const passage = corpus.find(entry => entry.id === id);
            const item = document.createElement("li");
            item.value = id;
            item.textContent = `${passage.title} — ${passage.text}`;
            get("passages").append(item);
        }
        get("sources").hidden = result.sources.length === 0;
        return result;
    } catch (error) {
        get("answer").textContent = error.message;
        throw error;
    } finally {
        get("explain").disabled = false;
        busy = false;
    }
}
get("form").addEventListener("submit", event => {
    event.preventDefault();
    const question = get("question").value.trim();
    if (question) showAnswer(question, activeMode).catch(() => {});
});

async function runPilot() {
    const results = [];
    try {
        await explain("Why can we see light in space?", "quick");
        for (const [index, example] of examples.entries()) {
            const modes = ["quick", "adaptive", "full"];
            for (const mode of [...modes.slice(index), ...modes.slice(0, index)]) {
                results.push(await explain(example.question, mode));
                Device.savePilot(JSON.stringify({ status: "running", results }));
            }
        }
        results.push(await explain("Who won the 2018 World Cup?", "adaptive"));
        const question = examples[1].question;
        get("question").value = question;
        setMode("adaptive");
        const ui = await showAnswer(question, "adaptive");
        Device.savePilot(JSON.stringify({ status: "complete", results, ui }));
    } catch (error) {
        Device.savePilot(JSON.stringify({ status: "error", error: error.message, results }));
    }
}
