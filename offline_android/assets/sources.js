"use strict";

const functionWords = new Set(
    "a about all an and any are as at be become because been both but by can cause could describe did difference do does during each else explain for from give happen has have how i if in into is it its job know like look make may me of on or other part play please put role say see should so some take tell than that the their them then there these they this through to use want was we were what when where which who why will with would you".split(" ")
);
const aliases = {
    absorption: "absorb",
    bending: "bend",
    causes: "cause",
    changes: "change",
    colour: "color",
    colours: "color",
    condensation: "condense",
    evaporation: "evaporate",
    goes: "go",
    leaves: "leaf",
    shines: "light",
    shining: "light",
    sunlight: "light",
    sunlit: "light",
};

function evidenceTerms(text) {
    const words = text.toLowerCase().replace(/['’]s\b/g, "").match(/[a-z]+|\d+(?:\.\d+)?/g) ?? [];
    return new Set(words.filter(word => !functionWords.has(word)).map(word => {
        if (Object.hasOwn(aliases, word)) return aliases[word];
        return word.length > 3 && !/(ss|is|us)$/.test(word) ? word.replace(/s$/, "") : word;
    }).filter(word => !functionWords.has(word)));
}

function evidenceCandidates(question) {
    const query = evidenceTerms(question);
    if (!query.size) return [];
    const ranked = corpus.map(passage => {
        const terms = evidenceTerms(`${passage.title} ${passage.text} ${passage.terms.join(" ")}`);
        const matches = [...query].filter(word => terms.has(word));
        return { passage, matches };
    }).filter(row => row.matches.length)
      .sort((a, b) => b.matches.length - a.matches.length || a.passage.id - b.passage.id)
      .slice(0, 3);
    const covered = new Set(ranked.flatMap(row => row.matches));
    if (covered.size !== query.size) return [];
    return ranked.flatMap(({ passage }) => {
        const excerpts = [];
        for (const text of passage.text.split(/(?<=[.!?]) +/)) {
            const prior = excerpts.at(-1);
            if (prior && /^(It|They|This|These|That|Those)\b/.test(text)) {
                prior.text += " " + text;
            } else {
                excerpts.push({ passage: passage.id, text });
            }
        }
        return excerpts;
    });
}

const selectionSchema = {
    type: "json_object",
    schema: {
        type: "object",
        properties: {
            sentences: { type: "array", items: { type: "integer" }, maxItems: 4 },
        },
        required: ["sentences"],
        additionalProperties: false,
    },
};

function pickSentences(raw, candidates) {
    let ids;
    try {
        ids = JSON.parse(raw).sentences;
    } catch {
        return [];
    }
    if (!Array.isArray(ids) || ids.length > 4 ||
        ids.some(id => !Number.isInteger(id) || id < 1 || id > candidates.length)) return [];
    return [...new Set(ids)].map(id => candidates[id - 1]);
}

async function explainFromSources(question, onStage) {
    const start = performance.now();
    const calls = [];
    const candidates = evidenceCandidates(question);
    let selected = [];
    if (candidates.length) {
        onStage("Selecting source sentences");
        const numbered = candidates.map(({ text }, i) => `${i + 1}. ${text}`).join("\n");
        const prompt = `Select up to four numbered excerpts that, together, directly answer the question. Include the cause or mechanism if asked. Skip unrelated excerpts. Select an empty list if the excerpts do not answer the question. Return the excerpt numbers in the sentences field.\n\nQuestion: ${question}\n\nExcerpts:\n${numbered}`;
        const begin = performance.now();
        const result = await callModel(prompt, 48, selectionSchema);
        calls.push({ role: "Source selection", milliseconds: Math.round(performance.now() - begin),
                     input: result.input, output: result.output, stop: result.stop });
        selected = pickSentences(result.text, candidates);
    }
    const answer = selected.length ? selected.map(({ text, passage }) => `${text} [${passage}]`).join(" ") : noEvidence;
    return { question, mode: "evidence", answer, sources: [...new Set(selected.map(s => s.passage))],
             candidates, selected, milliseconds: Math.round(performance.now() - start), calls };
}
