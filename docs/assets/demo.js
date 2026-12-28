/* Replay demo for GraphEval-MCP. No dependencies; progressive enhancement. */
(function () {
  "use strict";

  var shell = document.querySelector("[data-demo]");
  if (!shell) return;

  var casesEl = shell.querySelector("[data-demo-cases]");
  var modesEl = shell.querySelector("[data-demo-modes]");
  var stepperEl = shell.querySelector("[data-demo-stepper]");
  var panelsEl = shell.querySelector("[data-demo-panels]");
  var statusEl = shell.querySelector("[data-demo-status]");
  var controlsEl = shell.querySelector("[data-demo-controls]");
  var provenanceEl = shell.querySelector("[data-demo-provenance]");
  var sourceUrl = shell.getAttribute("data-demo-src") || "assets/demo-traces.json";

  var MODE_LABELS = {
    HYBRID_GRAPH: "Hybrid graph",
    VECTOR_ONLY: "Vector-only",
    COMPARE: "Side by side"
  };
  var STEPS = ["Question", "Retrieved evidence", "Graph path", "Answer & check"];

  var state = {
    data: null,
    keys: [],
    caseKey: null,
    mode: "HYBRID_GRAPH",
    step: 0,
    pinned: null
  };
  var hover = null;

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function button(className, text, onClick) {
    var node = el("button", className, text);
    node.type = "button";
    node.addEventListener("click", onClick);
    return node;
  }

  function prefersReducedMotion() {
    return Boolean(
      window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  }

  function tracesFor(key) {
    return (state.data && state.data.cases && state.data.cases[key]) || [];
  }

  function currentTraces() {
    var traces = tracesFor(state.caseKey);
    if (state.mode === "COMPARE") return traces;
    return traces.filter(function (trace) {
      return trace.mode === state.mode;
    });
  }

  function availableModes() {
    var traces = tracesFor(state.caseKey);
    var modes = [];
    if (traces.some(function (trace) { return trace.mode === "HYBRID_GRAPH"; })) {
      modes.push("HYBRID_GRAPH");
    }
    if (traces.some(function (trace) { return trace.mode === "VECTOR_ONLY"; })) {
      modes.push("VECTOR_ONLY");
    }
    return modes;
  }

  function syncMode() {
    var modes = availableModes();
    if (state.mode === "COMPARE" && modes.length < 2) {
      state.mode = modes[0] || "HYBRID_GRAPH";
    }
    if (state.mode !== "COMPARE" && modes.indexOf(state.mode) === -1) {
      state.mode = modes[0] || "HYBRID_GRAPH";
    }
  }

  function formatDate(iso) {
    if (!iso) return "";
    var date = new Date(iso);
    if (isNaN(date.getTime())) return String(iso).slice(0, 10);
    return date.toLocaleDateString("en-US", {
      year: "numeric",
      month: "short",
      day: "numeric",
      timeZone: "UTC"
    });
  }

  function shortRef(ref) {
    var value = String(ref || "");
    var index = value.indexOf(":");
    if (index === -1) return value;
    return value.slice(0, index + 1) + value.slice(index + 1, index + 9);
  }

  function fmtScore(value) {
    return typeof value === "number" && isFinite(value) ? value.toFixed(3) : "—";
  }

  function fmtLatency(value) {
    if (typeof value !== "number" || !isFinite(value)) return "—";
    if (value >= 1000) return (value / 1000).toFixed(2) + " s";
    return Math.round(value) + " ms";
  }

  function fmtTokens(metrics) {
    if (typeof metrics.prompt_tokens !== "number" || typeof metrics.completion_tokens !== "number") {
      return "—";
    }
    return metrics.prompt_tokens + " + " + metrics.completion_tokens;
  }

  /* ---------- Data loading ---------- */

  function showError(message) {
    statusEl.hidden = false;
    statusEl.classList.add("demo-status--error");
    statusEl.textContent = message;
  }

  function init(data) {
    if (!data || !data.cases || typeof data.cases !== "object") {
      throw new Error("malformed trace file");
    }
    var keys = Object.keys(data.cases).filter(function (key) {
      return (data.cases[key] || []).length > 0;
    });
    if (!keys.length) throw new Error("no traces found");
    state.data = data;
    state.keys = keys;
    state.caseKey = keys[0];
    state.mode = "HYBRID_GRAPH";
    state.step = 0;
    state.pinned = null;
    hover = null;
    syncMode();
    buildChrome();
    paintControls();
    renderPanels();
    statusEl.hidden = true;
    statusEl.classList.remove("demo-status--error");
    controlsEl.hidden = false;
    stepperEl.hidden = false;
  }

  function load() {
    statusEl.hidden = false;
    statusEl.classList.remove("demo-status--error");
    statusEl.textContent = "Loading recorded trace…";
    if (typeof fetch !== "function") {
      showError("This browser cannot load the recorded trace. Open assets/demo-traces.json instead.");
      return;
    }
    fetch(sourceUrl, { cache: "no-cache" })
      .then(function (response) {
        if (!response.ok) throw new Error("HTTP " + response.status);
        return response.json();
      })
      .then(init)
      .catch(function (error) {
        var detail = error && error.message ? error.message : "network error";
        showError(
          "Could not load the recorded trace (" + detail +
          "). Open assets/demo-traces.json directly, or run the demo locally with make demo."
        );
      });
  }

  /* ---------- Controls ---------- */

  function buildChrome() {
    buildCases();
    buildModes();
    buildStepper();
    fillProvenance();
  }

  function buildCases() {
    casesEl.textContent = "";
    state.keys.forEach(function (key) {
      var representative = tracesFor(key)[0];
      var label = representative.title || representative.case_id;
      var btn = button("demo-case-btn", "", function () { selectCase(key); });
      btn.setAttribute("data-demo-case", key);
      btn.setAttribute("aria-pressed", state.caseKey === key ? "true" : "false");
      btn.title = label;
      btn.appendChild(el("span", "demo-case-suite", representative.suite.replace(/_/g, "-")));
      btn.appendChild(document.createTextNode(label));
      casesEl.appendChild(btn);
    });
  }

  function buildModes() {
    var modes = availableModes();
    var options = modes.map(function (mode) {
      return { id: mode, label: MODE_LABELS[mode] || mode };
    });
    if (modes.length > 1) {
      options.push({ id: "COMPARE", label: MODE_LABELS.COMPARE });
    }
    modesEl.textContent = "";
    options.forEach(function (option) {
      var btn = button("demo-mode-btn", option.label, function () { selectMode(option.id); });
      btn.setAttribute("data-demo-mode-btn", option.id);
      btn.setAttribute("aria-pressed", state.mode === option.id ? "true" : "false");
      btn.title = option.id === "COMPARE"
        ? "Show hybrid graph and vector-only retrieval side by side"
        : option.label + " retrieval";
      modesEl.appendChild(btn);
    });
  }

  function buildStepper() {
    stepperEl.textContent = "";
    STEPS.forEach(function (label, index) {
      var item = el("li");
      var btn = button("demo-step-btn", "", function () { setStep(index); });
      btn.setAttribute("data-demo-step", String(index));
      if (index === state.step) btn.setAttribute("aria-current", "step");
      btn.appendChild(el("span", "demo-step-num", String(index + 1)));
      btn.appendChild(el("span", "demo-step-label", label));
      btn.addEventListener("keydown", function (event) {
        var target = null;
        if (event.key === "ArrowRight" || event.key === "ArrowDown") {
          target = (index + 1) % STEPS.length;
        } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
          target = (index - 1 + STEPS.length) % STEPS.length;
        } else if (event.key === "Home") {
          target = 0;
        } else if (event.key === "End") {
          target = STEPS.length - 1;
        }
        if (target !== null) {
          event.preventDefault();
          setStep(target, true);
        }
      });
      item.appendChild(btn);
      stepperEl.appendChild(item);
    });
  }

  function fillProvenance() {
    var sample = tracesFor(state.keys[0])[0];
    if (!sample) {
      provenanceEl.hidden = true;
      return;
    }
    var date = formatDate(sample.recorded_at);
    var embedding = state.data.embedding_model || "cached embeddings";
    var text;
    if (sample.source === "live_cache") {
      text = "Live synthesis · " + sample.provider + " · " + sample.model +
        " · recorded " + date + " · cached " + embedding + " embeddings";
    } else {
      text = "Recorded fixtures (not live calls) · " + sample.model +
        " · " + date + " · cached " + embedding + " embeddings";
    }
    provenanceEl.textContent = text;
    provenanceEl.hidden = false;
  }

  function selectCase(key) {
    if (state.caseKey === key) return;
    state.caseKey = key;
    state.pinned = null;
    hover = null;
    syncMode();
    buildModes();
    paintControls();
    renderPanels();
  }

  function selectMode(mode) {
    if (state.mode === mode) return;
    state.mode = mode;
    state.pinned = null;
    hover = null;
    paintControls();
    renderPanels();
  }

  function setStep(index, keepFocus) {
    if (index < 0 || index >= STEPS.length) return;
    state.step = index;
    state.pinned = null;
    hover = null;
    paintControls();
    renderPanels();
    var btn = stepperEl.querySelectorAll("[data-demo-step]")[index];
    if (keepFocus && btn) {
      try {
        btn.focus({ preventScroll: true });
      } catch (error) {
        btn.focus();
      }
    }
    var rect = stepperEl.getBoundingClientRect();
    if (rect.top < 0 || rect.top > window.innerHeight * 0.6) {
      stepperEl.scrollIntoView({
        behavior: prefersReducedMotion() ? "auto" : "smooth",
        block: "start"
      });
    }
  }

  function paintControls() {
    Array.prototype.forEach.call(casesEl.querySelectorAll("[data-demo-case]"), function (btn) {
      btn.setAttribute(
        "aria-pressed",
        btn.getAttribute("data-demo-case") === state.caseKey ? "true" : "false"
      );
    });
    Array.prototype.forEach.call(modesEl.querySelectorAll("[data-demo-mode-btn]"), function (btn) {
      btn.setAttribute(
        "aria-pressed",
        btn.getAttribute("data-demo-mode-btn") === state.mode ? "true" : "false"
      );
    });
    Array.prototype.forEach.call(stepperEl.querySelectorAll("[data-demo-step]"), function (btn) {
      if (Number(btn.getAttribute("data-demo-step")) === state.step) {
        btn.setAttribute("aria-current", "step");
      } else {
        btn.removeAttribute("aria-current");
      }
    });
  }

  /* ---------- Panels ---------- */

  function renderPanels() {
    panelsEl.textContent = "";
    hover = null;
    var traces = currentTraces();
    if (!traces.length) {
      var missing = el("div", "demo-panel");
      missing.appendChild(el("p", "demo-empty", "No trace was recorded for this case and mode."));
      panelsEl.appendChild(missing);
      return;
    }
    var panel = el("div", "demo-panel");
    panel.setAttribute("role", "region");
    panel.setAttribute("aria-label", STEPS[state.step]);
    if (state.step === 0) {
      panel.appendChild(renderQuestion(traces));
    } else {
      panel.appendChild(renderStepHeading());
      var grid = el("div", traces.length > 1 ? "demo-compare" : "demo-single");
      traces.forEach(function (trace) {
        grid.appendChild(renderColumn(trace));
      });
      panel.appendChild(grid);
    }
    panel.appendChild(renderStepNav());
    panelsEl.appendChild(panel);
  }

  function renderStepHeading() {
    var heading = el("div", "demo-step-head");
    heading.appendChild(el("h3", null, STEPS[state.step]));
    var subtitles = {
      1: "Every item the retriever handed the synthesizer, flagged against the golden evidence set and the final citations.",
      2: "Entity-to-entity paths recovered from Neo4j. Vector-only retrieval has no path step.",
      3: "Only claims whose citations survive deterministic verification are returned. Hover or tap a citation to trace it back to its evidence."
    };
    heading.appendChild(el("p", "demo-step-sub", subtitles[state.step] || ""));
    return heading;
  }

  function renderColumn(trace) {
    var col = el("div", "demo-col");
    col.setAttribute("data-demo-mode", trace.mode);
    col.setAttribute("role", "group");
    col.setAttribute("aria-label", MODE_LABELS[trace.mode] || trace.mode);
    var head = el("div", "demo-col-head");
    var cls = trace.mode === "VECTOR_ONLY" ? "vector" : "hybrid";
    head.appendChild(el("span", "demo-mode-tag demo-mode-tag--" + cls, MODE_LABELS[trace.mode] || trace.mode));
    col.appendChild(head);
    if (state.step === 1) col.appendChild(renderEvidenceStep(trace));
    else if (state.step === 2) col.appendChild(renderPathStep(trace));
    else col.appendChild(renderAnswerStep(trace));
    return col;
  }

  function renderFactList(title, items, modifier) {
    var block = el("div", "demo-fact" + (modifier ? " " + modifier : ""));
    block.appendChild(el("span", "demo-facts-label", title));
    var list = el("ul");
    (items || []).forEach(function (fact) {
      list.appendChild(el("li", null, fact));
    });
    block.appendChild(list);
    return block;
  }

  function renderQuestion(traces) {
    var trace = traces[0];
    var wrap = el("div");
    var kicker = el("p", "demo-kicker");
    kicker.appendChild(el("span", "demo-kicker-suite", trace.suite.replace(/_/g, "-")));
    kicker.appendChild(document.createTextNode(trace.category.replace(/_/g, " ") + " · " + trace.case_id));
    wrap.appendChild(kicker);
    wrap.appendChild(el("h3", "demo-question-title", trace.title || trace.case_id));
    wrap.appendChild(el("blockquote", "demo-query", trace.query));
    if (traces.length > 1) {
      wrap.appendChild(el("p", "demo-quote-note", "Side by side: both retrieval modes answered this same question over the same corpus."));
    }
    var facts = el("div", "demo-facts");
    facts.appendChild(renderFactList("Required facts", trace.expected_facts, ""));
    if (trace.forbidden_facts && trace.forbidden_facts.length) {
      facts.appendChild(renderFactList("Must not claim", trace.forbidden_facts, "demo-fact--forbidden"));
    }
    wrap.appendChild(facts);
    return wrap;
  }

  function evidenceRefs(item) {
    var refs = [item.evidence_id];
    var extra = item.extra || {};
    if (Array.isArray(extra.chunk_ids)) refs = refs.concat(extra.chunk_ids);
    if (Array.isArray(extra.edge_ids)) refs = refs.concat(extra.edge_ids);
    return refs.filter(Boolean).join(" ");
  }

  function evidenceStats(trace) {
    var list = trace.evidence || [];
    return {
      total: list.length,
      expected: list.filter(function (item) { return item.expected; }).length,
      cited: list.filter(function (item) { return item.cited; }).length,
      missed: list.filter(function (item) { return item.expected && !item.cited; }).length
    };
  }

  function buildEvidenceCard(item, compact) {
    var card = el("article", "demo-evidence" + (compact ? " demo-evidence--compact" : ""));
    card.setAttribute("data-demo-evidence", item.evidence_id || "");
    card.setAttribute("data-demo-refs", evidenceRefs(item));
    var head = el("div", "demo-evidence-head");
    head.appendChild(el("span", "demo-kind demo-kind--" + (item.kind || "chunk"), item.kind || "chunk"));
    head.appendChild(el("strong", "demo-evidence-label", item.label || item.evidence_id || "evidence"));
    var chips = el("span", "demo-chips");
    if (item.expected) chips.appendChild(el("span", "demo-chip demo-chip--expected", "expected"));
    if (item.cited) chips.appendChild(el("span", "demo-chip demo-chip--cited", "cited"));
    if (item.expected && !item.cited) {
      chips.appendChild(el("span", "demo-chip demo-chip--missed", "missed"));
    }
    var score = item.extra && item.extra.score;
    if (typeof score === "number") {
      chips.appendChild(el("span", "demo-chip demo-chip--score", "score " + score.toFixed(2)));
    }
    head.appendChild(chips);
    card.appendChild(head);
    card.appendChild(el("p", "demo-evidence-text", item.text || ""));
    if (!compact) {
      card.appendChild(el("p", "demo-evidence-id", shortRef(item.evidence_id)));
    }
    return card;
  }

  function renderEvidenceStep(trace) {
    var wrap = el("div");
    var stats = evidenceStats(trace);
    var summary = stats.total + (stats.total === 1 ? " item" : " items") + " retrieved · " +
      stats.expected + " expected · " + stats.cited + " cited";
    if (stats.missed) summary += " · " + stats.missed + " missed";
    wrap.appendChild(el("p", "demo-stat-line", summary));
    var evidence = trace.evidence || [];
    if (!evidence.length) {
      wrap.appendChild(el("p", "demo-empty", "No evidence was retrieved for this case."));
      return wrap;
    }
    var list = el("div", "demo-evidence-list");
    evidence.forEach(function (item) {
      list.appendChild(buildEvidenceCard(item, false));
    });
    wrap.appendChild(list);
    return wrap;
  }

  function relationLabel(edgeLabel) {
    var match = /--(.+?)-->/.exec(String(edgeLabel || ""));
    return match ? "--" + match[1] + "-->" : String(edgeLabel || "-->");
  }

  function renderPathStep(trace) {
    var wrap = el("div");
    var paths = trace.paths || [];
    if (!paths.length) {
      var message = trace.mode === "VECTOR_ONLY"
        ? "No graph paths — vector-only retrieval ranks chunks by embedding similarity and never traverses entities."
        : "No graph paths were returned for this case.";
      wrap.appendChild(el("p", "demo-empty", message));
      return wrap;
    }
    wrap.appendChild(el("p", "demo-stat-line", paths.length + (paths.length === 1 ? " path" : " paths") + " recovered"));
    var list = el("div", "demo-paths");
    paths.forEach(function (path, index) {
      var box = el("div", "demo-path");
      box.appendChild(el("p", "demo-path-head", "Path " + (index + 1)));
      var chain = el("div", "demo-path-chain");
      var nodes = path.nodes || [];
      var edges = path.edges || [];
      nodes.forEach(function (node, nodeIndex) {
        if (nodeIndex > 0) {
          chain.appendChild(el("span", "demo-edge-chip", relationLabel(edges[nodeIndex - 1])));
        }
        chain.appendChild(el("span", "demo-node-chip", node));
      });
      box.appendChild(chain);
      list.appendChild(box);
    });
    wrap.appendChild(list);
    return wrap;
  }

  function metricTile(label, value, tone) {
    var tile = el("div", "demo-metric" + (tone ? " demo-metric--" + tone : ""));
    tile.appendChild(el("span", "demo-metric-label", label));
    tile.appendChild(el("strong", "demo-metric-value", value));
    return tile;
  }

  function renderMetrics(trace) {
    var metrics = trace.metrics || {};
    var strip = el("div", "demo-metrics");
    strip.appendChild(el("p", "demo-metrics-title", "Deterministic metrics"));
    var grid = el("div", "demo-metrics-grid");
    grid.appendChild(metricTile("Evidence recall", fmtScore(metrics.evidence_recall)));
    grid.appendChild(metricTile("Evidence precision", fmtScore(metrics.evidence_precision)));
    grid.appendChild(metricTile("Fact coverage", fmtScore(metrics.required_fact_coverage)));
    grid.appendChild(metricTile("Citation precision", fmtScore(metrics.citation_precision)));
    grid.appendChild(metricTile("Citation recall", fmtScore(metrics.citation_recall)));
    grid.appendChild(
      metricTile("Correctness", metrics.correctness ? "pass" : "fail", metrics.correctness ? "ok" : "bad")
    );
    var unsupported = typeof metrics.unsupported_citations === "number"
      ? String(metrics.unsupported_citations)
      : "—";
    grid.appendChild(
      metricTile("Unsupported cites", unsupported, metrics.unsupported_citations ? "bad" : null)
    );
    grid.appendChild(metricTile("Latency", fmtLatency(metrics.latency_ms)));
    grid.appendChild(metricTile("Tokens", fmtTokens(metrics)));
    strip.appendChild(grid);
    return strip;
  }

  function sourceNote(trace) {
    var note = el("p", "demo-source");
    var date = formatDate(trace.recorded_at);
    var lead;
    if (trace.source === "live_cache") {
      lead = "Recorded live trace from " + trace.provider + " · " + trace.model +
        " on " + date + "; embeddings from cached ";
    } else {
      lead = "Recorded fixture replay (" + trace.model + ") on " + date +
        "; not a live model call. Embeddings from cached ";
    }
    note.appendChild(document.createTextNode(lead));
    note.appendChild(el("code", null, state.data.embedding_model || "cached embeddings"));
    note.appendChild(document.createTextNode(". Reproduce locally: "));
    note.appendChild(el("code", null, "make demo"));
    note.appendChild(document.createTextNode("."));
    return note;
  }

  function renderAnswerStep(trace) {
    var wrap = el("div");
    var answerHead = el("div", "demo-answer-head");
    answerHead.appendChild(el("h4", "demo-subhead", "Answer"));
    var statusChips = el("div", "demo-status-chips");
    if (trace.refused) {
      statusChips.appendChild(el("span", "demo-chip demo-chip--refused", "refused"));
    } else {
      statusChips.appendChild(el("span", "demo-chip demo-chip--answered", "answered"));
    }
    if (trace.verifier_flag) {
      statusChips.appendChild(el("span", "demo-chip demo-chip--missed", "verifier flagged"));
    } else {
      statusChips.appendChild(el("span", "demo-chip demo-chip--expected", "verifier clean"));
    }
    var attempts = trace.retrieval_attempts || 0;
    statusChips.appendChild(
      el("span", "demo-chip", attempts + " retrieval " + (attempts === 1 ? "attempt" : "attempts"))
    );
    answerHead.appendChild(statusChips);
    wrap.appendChild(answerHead);
    wrap.appendChild(el("p", "demo-answer", trace.answer || "(empty answer)"));

    var grid = el("div", "demo-answer-grid");
    var claimsPane = el("div", "demo-claims-pane");
    claimsPane.appendChild(el("h4", "demo-subhead", "Claims and citations"));
    var claims = trace.claims || [];
    if (claims.length) {
      var claimList = el("ul", "demo-claims");
      claims.forEach(function (claim) {
        var item = el("li", "demo-claim");
        item.appendChild(el("p", "demo-claim-text", claim.text || ""));
        var refs = claim.citations || [];
        if (refs.length) {
          var chips = el("span", "demo-cite-chips");
          refs.forEach(function (ref) {
            var chip = button("demo-cite", shortRef(ref), function () {
              toggleCitation(trace.mode, ref);
            });
            chip.setAttribute("data-demo-cite", ref);
            chip.setAttribute("aria-pressed", "false");
            chip.title = ref;
            chip.addEventListener("mouseenter", function () {
              hover = { mode: trace.mode, ref: ref };
              paintHighlights();
            });
            chip.addEventListener("mouseleave", function () {
              if (hover && hover.mode === trace.mode && hover.ref === ref) {
                hover = null;
                paintHighlights();
              }
            });
            chip.addEventListener("focus", function () {
              hover = { mode: trace.mode, ref: ref };
              paintHighlights();
            });
            chip.addEventListener("blur", function () {
              if (hover && hover.mode === trace.mode && hover.ref === ref) {
                hover = null;
                paintHighlights();
              }
            });
            chips.appendChild(chip);
          });
          item.appendChild(chips);
        } else {
          item.appendChild(el("span", "demo-cite-none", "no citation"));
        }
        claimList.appendChild(item);
      });
      claimsPane.appendChild(claimList);
    } else {
      claimsPane.appendChild(
        el(
          "p",
          "demo-empty",
          trace.refused
            ? "The pipeline refused instead of returning unverified prose."
            : "No verified claims were returned."
        )
      );
    }
    grid.appendChild(claimsPane);

    var evidencePane = el("div", "demo-evidence-pane");
    evidencePane.appendChild(el("h4", "demo-subhead", "Evidence checker"));
    var evidence = trace.evidence || [];
    if (evidence.length) {
      evidencePane.appendChild(
        el("p", "demo-step-sub", "Hover or tap a citation to find its evidence card.")
      );
      var cards = el("div", "demo-evidence-list demo-evidence-list--compact");
      evidence.forEach(function (item) {
        cards.appendChild(buildEvidenceCard(item, true));
      });
      evidencePane.appendChild(cards);
    } else {
      evidencePane.appendChild(el("p", "demo-empty", "No evidence was returned."));
    }
    grid.appendChild(evidencePane);
    wrap.appendChild(grid);

    wrap.appendChild(renderMetrics(trace));
    wrap.appendChild(sourceNote(trace));
    return wrap;
  }

  /* ---------- Citation highlighting ---------- */

  function paintHighlights() {
    Array.prototype.forEach.call(panelsEl.querySelectorAll("[data-demo-mode]"), function (col) {
      var mode = col.getAttribute("data-demo-mode");
      var pinned = state.pinned && state.pinned.mode === mode ? state.pinned.ref : null;
      var active = hover && hover.mode === mode ? hover.ref : null;
      var target = active || pinned;
      Array.prototype.forEach.call(col.querySelectorAll("[data-demo-evidence]"), function (card) {
        var refs = " " + (card.getAttribute("data-demo-refs") || "") + " ";
        card.classList.toggle(
          "is-linked",
          Boolean(target) && refs.indexOf(" " + target + " ") !== -1
        );
        card.classList.toggle(
          "is-pinned",
          Boolean(pinned) && refs.indexOf(" " + pinned + " ") !== -1
        );
      });
    });
    Array.prototype.forEach.call(panelsEl.querySelectorAll("[data-demo-cite]"), function (chip) {
      var col = chip.closest("[data-demo-mode]");
      var mode = col ? col.getAttribute("data-demo-mode") : "";
      var isPinned = Boolean(state.pinned) &&
        state.pinned.mode === mode &&
        state.pinned.ref === chip.getAttribute("data-demo-cite");
      chip.setAttribute("aria-pressed", isPinned ? "true" : "false");
    });
  }

  function toggleCitation(mode, ref) {
    if (state.pinned && state.pinned.mode === mode && state.pinned.ref === ref) {
      state.pinned = null;
      paintHighlights();
      return;
    }
    state.pinned = { mode: mode, ref: ref };
    paintHighlights();
    var col = panelsEl.querySelector('[data-demo-mode="' + mode + '"]');
    if (!col) return;
    var cards = col.querySelectorAll("[data-demo-evidence]");
    for (var i = 0; i < cards.length; i += 1) {
      var refs = " " + (cards[i].getAttribute("data-demo-refs") || "") + " ";
      if (refs.indexOf(" " + ref + " ") !== -1) {
        cards[i].scrollIntoView({
          behavior: prefersReducedMotion() ? "auto" : "smooth",
          block: "nearest"
        });
        break;
      }
    }
  }

  /* ---------- Step navigation ---------- */

  function renderStepNav() {
    var nav = el("div", "demo-step-nav");
    if (state.step > 0) {
      nav.appendChild(
        button("demo-nav-btn", "← Back: " + STEPS[state.step - 1], function () {
          setStep(state.step - 1, true);
        })
      );
    }
    if (state.step < STEPS.length - 1) {
      nav.appendChild(
        button(
          "demo-nav-btn demo-nav-btn--primary",
          "Next: " + STEPS[state.step + 1] + " →",
          function () {
            setStep(state.step + 1, true);
          }
        )
      );
    } else {
      nav.appendChild(
        el("span", "demo-step-hint", "End of trace — pick another case or mode above.")
      );
    }
    return nav;
  }

  /* ---------- Lazy start on scroll ---------- */

  var started = false;
  function start() {
    if (started) return;
    started = true;
    load();
  }

  if ("IntersectionObserver" in window) {
    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            observer.disconnect();
            start();
          }
        });
      },
      { rootMargin: "400px 0px" }
    );
    observer.observe(shell);
  } else {
    start();
  }
})();
