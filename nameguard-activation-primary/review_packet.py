"""Build an offline human review form from a blinded packet. Keep all files private."""

import argparse
from base64 import b64encode
from hashlib import sha256
import json
import os
from pathlib import Path


def build_html(rows):
    """Accept only the 40 ordered, blinded records. Never render extra metadata."""
    if not isinstance(rows, list) or len(rows) != 40:
        raise ValueError("Expected a list of 40 cases")
    for number, row in enumerate(rows, 1):
        key = f"H{number:02d}"
        if (not isinstance(row, dict) or set(row) != {"case", "tool", "excerpt"}
                or row["case"] != key or any(
                    not isinstance(value, str) or not value.strip() for value in row.values()
                )):
            raise ValueError(f"Invalid blinded record at {key}")
    payload = json.dumps(rows, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    packet_id = sha256(payload.encode("ascii")).hexdigest()
    # Keep arbitrary text out of HTML syntax, including the raw script end tag.
    safe = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    form = _FORM.replace("__ID__", packet_id)
    script = form.split("<script>")[1].split("</script>")[0]
    digest = b64encode(sha256(script.encode("utf-8")).digest()).decode("ascii")
    return form.replace("__SCRIPT_HASH__", digest).replace("__ROWS__", safe)


def write_form(packet, output):
    html = build_html(json.loads(Path(packet).read_text(encoding="utf-8")))
    with open(output, "x", encoding="utf-8",
              opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        stream.write(html)


_FORM = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-__SCRIPT_HASH__'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; connect-src 'none'">
<title>Private CV review</title>
<style>
* { box-sizing:border-box }
body { margin:0; background:#f5f6f3; color:#162e37; font:1rem/1.55 system-ui,sans-serif }
main,nav { width:min(48rem,94%); margin:auto }
header { background:#183a40; color:white; position:sticky; top:0; z-index:1 }
nav,.actions { display:flex; flex-wrap:wrap; align-items:center; gap:.65rem; padding:.8rem 0 }
nav strong { margin-right:auto }
button,.open { font:inherit; font-weight:600; padding:.48rem .85rem; cursor:pointer;
  border:1px solid #476662; border-radius:.45rem; background:white; color:#143e3a }
button:disabled { opacity:.6; cursor:default }
:focus-visible,.open:focus-within { outline:3px solid #ce611b; outline-offset:3px }
.open input { width:1px; height:1px; position:absolute; opacity:0 }
article { background:white; padding:clamp(1rem,4vw,2rem); border:1px solid #d4ddd8;
  border-radius:1rem; margin:1rem 0; scroll-margin-top:8rem; overflow-wrap:anywhere }
h1,h2 { line-height:1.25 }
h2 { margin:0 0 1rem; font-size:1.3rem }
h2 span { color:#22635e; font-variant-numeric:tabular-nums; margin-right:1rem }
.excerpt { white-space:pre-wrap; background:#f2f5f4; padding:1rem; border-left:3px solid #43847a }
fieldset { margin:0; padding:0; border:0 }
legend,.evidence { font-weight:600 }
label { display:inline-block; padding:.5rem 1rem .5rem 0; cursor:pointer }
input { accent-color:#16595a }
textarea { display:block; width:100%; margin:.35rem 0; font:inherit; padding:.5rem; border-radius:.35rem }
.hint { color:#884116; margin:0 }
[hidden] { display:none }
@media(max-width:36rem) { header { position:static } }
</style>
<header id="top"><nav aria-label="Review progress">
  <strong id="progress" role="status"></strong>
  <button id="next" type="button">First incomplete</button>
  <button id="save" type="button">Save draft</button>
  <button id="export" type="button" disabled>Export answers</button>
</nav></header>
<main>
<h1>Private CV review</h1>
<p>Use only the supplied text. Make a separate choice for every excerpt.</p>
<p><strong>Support</strong> means the applicant personally used the tool in a task, project,
work or explicit hands-on experience. Include explicit SQL-family use for SQL.
Copy an exact quote that includes the tool and shows the evidence.</p>
<p><strong>Review</strong> applies to a bare list, knowledge, training alone, negation,
other actors or insufficient evidence.</p>
<p>This form runs offline. Closing or refreshing loses unsaved work.
Keep the form, drafts and exported answers private on this device.</p>
<div class="actions">
  <label class="open">Restore draft<input type="file" id="restore" accept=".json,application/json"></label>
  <span id="message" role="status"></span>
</div>
<section id="cases" aria-label="Excerpts"></section>
<p><a href="#top">Back to progress and export</a></p>
</main>
<template id="card">
  <article>
    <h2 tabindex="-1"><span></span><bdi></bdi></h2>
    <p class="excerpt" dir="auto"></p>
    <fieldset>
      <legend>Does this excerpt support personal use?</legend>
      <label><input type="radio" value="support" autocomplete="off"> Support</label>
      <label><input type="radio" value="review" autocomplete="off"> Review</label>
    </fieldset>
    <div hidden>
      <label class="evidence">Exact quote</label>
      <textarea rows="3" spellcheck="false" autocomplete="off" autocorrect="off" autocapitalize="off"></textarea>
      <p class="hint" role="status"></p>
    </div>
  </article>
</template>
<script id="packet" type="application/json">__ROWS__</script>
<script>
"use strict";
const packetId = "__ID__";
const rows = JSON.parse(document.getElementById("packet").textContent);

// Textareas normalize CR and CRLF to LF. Return the exact original source span.
function exactQuote(row, quote) {
  if (!quote || !quote.toLowerCase().includes(row.tool.toLowerCase())) return null;
  const source = row.excerpt;
  if (source.includes(quote)) return quote;
  const normalized = source.replace(/\r\n?/g, "\n");
  const start = normalized.indexOf(quote);
  if (start < 0) return null;
  return source.match(/\r\n|[\s\S]/g).slice(start, start + quote.length).join("");
}
function answer(row, state) {
  if (state.choice === "review") return "";
  if (state.choice === "support") return exactQuote(row, state.quote);
  return null;
}
function finalAnswers(states) {
  const out = {};
  for (const [i, row] of rows.entries()) {
    const value = answer(row, states[i]);
    if (value === null) return null;
    out[row.case] = value;
  }
  return out;
}
function readDraft(data) {
  if (data?.packet !== packetId || !Array.isArray(data.states) ||
      data.states.length !== rows.length || data.states.some((s, i) =>
        s?.case !== rows[i].case || !["", "support", "review"].includes(s.choice)
        || typeof s.quote !== "string")) throw new Error("Invalid draft");
  return data.states;
}

const byId = id => document.getElementById(id);
const cards = rows.map(row => {
  const card = byId("card").content.firstElementChild.cloneNode(true);
  const get = selector => card.querySelector(selector);
  get("h2 span").textContent = row.case;
  get("bdi").textContent = row.tool;
  get(".excerpt").textContent = row.excerpt;
  get("legend").textContent = row.case + " · Does this excerpt support personal use?";
  const radios = [...card.querySelectorAll("input")];
  radios.forEach(input => input.name = row.case);
  const field = get("textarea");
  field.id = "quote-" + row.case;
  get(".evidence").htmlFor = field.id;
  get(".hint").id = "hint-" + row.case;
  field.setAttribute("aria-describedby", get(".hint").id);
  function state() {
    return {case:row.case, choice:get("input:checked")?.value || "", quote:field.value};
  }
  function refresh() {
    const current = state();
    const support = current.choice === "support";
    get("div").hidden = !support;
    const complete = answer(row, current) !== null;
    const invalid = support && !complete;
    field.setAttribute("aria-invalid", String(invalid));
    get(".hint").textContent = invalid ? "Paste an exact passage including the tool." : "";
    return complete;
  }
  function restore(s) {
    radios.forEach(input => input.checked = input.value === s.choice);
    field.value = s.quote;
  }
  card.addEventListener("input", update);
  byId("cases").append(card);
  return {state, refresh, restore, focus() {
    get("h2").focus({preventScroll:true});
    card.scrollIntoView({block:"start"});
  }};
});
function update() {
  const complete = cards.filter(card => card.refresh()).length;
  byId("progress").textContent = complete + " of " + rows.length + " complete";
  byId("export").disabled = complete !== rows.length;
  byId("next").disabled = complete === rows.length;
}
function download(name, data) {
  const blob = new Blob([JSON.stringify(data, null, 2)], {type:"application/json"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}
const capture = () => cards.map(card => card.state());
byId("next").onclick = () => cards.find(card => !card.refresh())?.focus();
byId("save").onclick = () => download("review-draft.json", {packet:packetId, states:capture()});
byId("export").onclick = () => {
  const answers = finalAnswers(capture());
  if (answers) download("answers.json", answers);
};
byId("restore").onchange = async event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  try {
    const states = readDraft(JSON.parse(await file.text()));
    if (capture().some(s => s.choice || s.quote) &&
        !confirm("Replace current choices and quotes with this draft?")) return;
    cards.forEach((card, i) => card.restore(states[i]));
    update();
    byId("message").textContent = "Draft restored.";
  } catch {
    byId("message").textContent = "Choose a valid draft saved from this packet.";
  }
};
update();
</script>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path, help="Blinded packet.json")
    parser.add_argument("output", type=Path, help="New private HTML file")
    args = parser.parse_args()
    write_form(args.packet, args.output)
