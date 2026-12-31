// Nodes 0.2.0 had the inputs "passes" and "resize_between_passes". A saved workflow keeps its values by their place, so
// without this every value after them would land on the wrong input.
import { app } from "../../scripts/app.js";

const REMOVED = ["passes", "resize_between_passes"];
const PLACE = 8; // of "passes" among the saved values. Today a switch is there, so a number tells an old workflow.

/** True if the workflow used them. */
function takePassesOut(info) {
  let values = info.widgets_values, passes;
  if (Array.isArray(values) && typeof values[PLACE] === "number") {
    passes = values[PLACE];
    info.widgets_values = [...values.slice(0, PLACE), ...values.slice(PLACE + REMOVED.length)];
  } else if (values && !Array.isArray(values) && "passes" in values) {
    passes = values.passes;
    values = { ...values };
    for (const name of REMOVED) delete values[name];
    info.widgets_values = values;
  } else return false;
  let linked = false;
  if (Array.isArray(info.inputs)) {
    // Their places for a link go too. One with a link is left to the front end: some drop it, else the node refuses it.
    linked = info.inputs.some((i) => i.name === "passes" && i.link != null);
    info.inputs = info.inputs.filter((i) => !REMOVED.includes(i.name) || i.link != null);
  }
  return linked || passes > 1;
}

function tell() {
  const summary = "SR Upscale: Passes is gone";
  const detail = "This workflow used Passes. It now upscales once. For a larger picture choose a larger scale, up to 16x. " +
    "For cleaner detail turn ultra_upscale on.";
  const toast = app.extensionManager?.toast;
  if (toast?.add) toast.add({ severity: "warn", summary, detail });
  else console.warn(`${summary}. ${detail}`);
}

app.registerExtension({
  name: "SRUpscale.Passes",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "SRUpscale") return;
    const configure = nodeType.prototype.configure;
    nodeType.prototype.configure = function (info) {
      const used = takePassesOut(info);
      const result = configure.apply(this, arguments);
      if (used) tell();
      return result;
    };
  },
});
