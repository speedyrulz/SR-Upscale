// Nodes 0.2.0 had the inputs "passes" and "resize_between_passes". A saved workflow keeps its values by their place, so
// without this every value after them would land on the wrong input.
import { app } from "../../scripts/app.js";

const REMOVED = ["passes", "resize_between_passes"];
const PLACE = 8; // of "passes" among the saved values. Today a switch is there, so a number tells an old workflow.

function takePassesOut(info) {
  let values = info.widgets_values, passes = 1;
  if (Array.isArray(values)) {
    if (typeof values[PLACE] !== "number") return 1;
    passes = values[PLACE];
    info.widgets_values = [...values.slice(0, PLACE), ...values.slice(PLACE + REMOVED.length)];
  } else if (values && typeof values === "object" && "passes" in values) {
    passes = Number(values.passes);
    values = { ...values };
    for (const name of REMOVED) delete values[name];
    info.widgets_values = values;
  } else return 1;
  // The places for a link go too. One that is linked stays, so that the node can say what is wrong with it.
  if (Array.isArray(info.inputs)) info.inputs = info.inputs.filter((i) => !REMOVED.includes(i.name) || i.link != null);
  return passes;
}

function tell(passes) {
  const summary = "SR Upscale: Passes is gone";
  const detail = `This workflow used ${passes} passes and now upscales once. For a larger picture choose a larger scale, ` +
    "up to 16x. For cleaner detail turn ultra_upscale on.";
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
      const passes = takePassesOut(info);
      const result = configure.apply(this, arguments);
      if (passes > 1) tell(passes);
      return result;
    };
  },
});
