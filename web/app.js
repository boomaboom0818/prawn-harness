"use strict";
const $ = selector => document.querySelector(selector);
const input = $("textarea"), thread = $("#thread"), chats = [];
let active, pending, ready = false;
const headers = {"X-Prawn": $("meta[name=prawn-token]").content, "Content-Type":"application/json"};
function item(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}
function menu(open) {
  $("#sidebar").classList.toggle("open",open);
  $("#shade").hidden = !open;
  $("#openNav").setAttribute("aria-expanded", String(open));
  $("main").inert = open;
  if (open) $("#closeNav").focus();
  else input.focus();
}
$("#openNav").onclick = () => menu(true);
$("#closeNav").onclick = $("#shade").onclick = () => menu(false);
document.onkeydown = e => { if(e.key==="Escape") menu(false); };
function controls() {
  input.disabled = !ready || !!pending;
  $("#send").disabled = input.disabled || !input.value.trim();
  $("#send").hidden = !!pending;
  $("#stop").hidden = !pending;
  $("#examples").hidden = !!active.messages.length || !ready;
}
function render() {
  const {messages,error} = active;
  const stats = active.stats || [];
  const totals = stats.reduce((sum, turn) => ({
    input: sum.input + turn.input, output: sum.output + turn.output,
    tools: sum.tools + turn.tools, failed: sum.failed + (turn.failed || 0), complete: sum.complete && turn.complete
  }), {input:0,output:0,tools:0,failed:0,complete:true});
  $("#usage").hidden = !stats.length;
  $("#usage").textContent = (totals.complete
    ? totals.input.toLocaleString() + " input tokens / " + totals.output.toLocaleString() + " output tokens"
    : "Token count unavailable") + " / " + totals.tools + " tool calls" + (totals.failed ? " / " + totals.failed + " failed or denied" : "");
  $("#title").textContent = messages[0]?.content || "New chat";
  $("#remove").hidden = thread.hidden = !messages.length;
  $("#intro").hidden = !thread.hidden;
  $("#issue").hidden = !error;
  $("#issue span").textContent = error || "";
  $("#recent").replaceChildren();
  thread.replaceChildren();
  for (const chat of chats) {
    if (!chat.messages.length) continue;
    const button = item("button","");
    button.append(item("span",chat.messages[0].content));
    if(chat===active) button.setAttribute("aria-current","page");
    button.onclick = () => select(chat);
    $("#recent").append(button);
  }
  if(!$("#recent").childElementCount) $("#recent").append(item("p","No chats yet"));
  for (const {role,content} of messages) {
    const line = item("article",content);
    line.className = role;
    thread.append(line);
  }
  if(pending) thread.append(item("p","Working…"));
  thread.scrollTop = thread.scrollHeight;
  controls();
}
function select(chat) {
  cancel();
  active = chat || {messages:[],draft:""};
  input.value = active.draft;
  render();
  menu(false);
}
function cancel() {
  if(!pending) return;
  pending.abort();
  pending = null;
  input.value = active.draft = active.messages.pop().content;
  render();
  input.focus();
}
$("#stop").onclick = cancel;
$("#new").onclick = () => select();
$("#remove").onclick = () => {
  if (confirm("Delete this chat from this window?")) {
    chats.splice(chats.indexOf(active),1);
    select();
  }
};
input.oninput = () => { active.draft = input.value; active.error = ""; $("#issue").hidden = true; controls(); };
input.onkeydown = e => {
  if (e.key==="Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("form").requestSubmit();
  }
};
async function send() {
  const content = input.value.trim();
  if (!content || !ready || pending) return;
  const controller = pending = new AbortController();
  const messages = active.messages;
  if (!chats.includes(active)) chats.unshift(active);
  messages.push({role:"user",content});
  input.value = active.draft = active.error = "";
  render();
  try {
    const response = await fetch("/api/chat", {method:"POST",headers,
      body:JSON.stringify({messages:messages.slice(-23)}),signal:controller.signal});
    const data = await response.json();
    if (controller!==pending) return;
    if (!response.ok || !data.reply) {
      active.error = data.error || "No answer received. Try again.";
      cancel();
      return;
    }
    if (data.usage) (active.stats ??= []).push(data.usage);
    messages.push({role:"assistant",content:data.reply});
    pending = null;
    render();
    input.focus();
  } catch {
    if(controller!==pending) return;
    active.error = "Connection lost. Your question is ready to retry.";
    cancel();
  }
}
$("form").onsubmit = e => {e.preventDefault(); send();};
for (const prompt of ["Explain how a circuit works","Solve 3x + 7 = 22","Draft an extension email"]) {
  const button = item("button",prompt);
  button.onclick = () => { input.value = prompt; send(); };
  $("#examples").append(button);
}
let timer, checking = false;
function size(bytes) {
  return bytes >= 1e9 ? (bytes / 1e9).toFixed(2) + " GB" : Math.ceil(bytes / 1e6) + " MB";
}
function showSetup({model,bytes,downloaded,state,error,accelerator}) {
  ready = false;
  controls();
  $("#status").textContent = "Setup";
  if ($("#setup-hw")) $("#setup-hw").textContent = "Optional preview model · " + (accelerator || "CPU (Balanced)");
  $("#model").textContent = model;
  $("#size").textContent = size(bytes);
  const bar = $("progress"), button = $("#download");
  const busy = state === "downloading" || state === "starting";
  bar.hidden = !busy;
  if (state === "downloading" && bytes > 0) {
    bar.max = bytes;
    bar.value = downloaded;
  } else bar.removeAttribute("value");
  $("#demo").hidden = busy;
  $("#demo").onclick = async () => {
    await fetch("/api/demo", {method:"POST",headers});
    await statusCheck();
  };
  button.hidden = busy;
  button.disabled = false;
  button.textContent = state === "blocked" ? "Check again" :
    state === "error" ? "Try again" : downloaded > 0 ? "Continue setup" : "Download and set up";
  button.onclick = state === "blocked" ? statusCheck : download;
  $("#setup-state").textContent = {
    downloading: "Downloading " + size(downloaded) + " of " + size(bytes),
    starting: "Verifying your model...",
    ready: downloaded > 0 ? "Continue from your previous setup." : "Connect to Wi-Fi before downloading.",
    blocked: "Setup needs your attention.",
    error: "Setup paused."
  }[state];
  $("#setup-error").hidden = !error;
  $("#setup-error").textContent = error || "";
  return busy;
}
async function download() {
  clearTimeout(timer);
  $("#download").disabled = true;
  $("#setup-error").hidden = true;
  try {
    const response = await fetch("/api/setup",{method:"POST",headers,body:"{}",signal:AbortSignal.timeout(15000)});
    if (!response.ok) {
      const data = await response.json();
      throw Error(data.error || "Please try again.");
    }
    await statusCheck();
  } catch (error) {
    $("#setup-error").textContent = error.message;
    $("#setup-error").hidden = false;
    $("#download").disabled = false;
    timer = setTimeout(statusCheck,45000);
  }
}
async function statusCheck() {
  if (checking) return;
  checking = true;
  clearTimeout(timer);
  let delay = 45000;
  const badge = $("#status");
  try {
    const response = await fetch("/api/status",{headers,cache:"no-store",signal:AbortSignal.timeout(10000)});
    const data = await response.json();
    const {mode,model,accelerator} = data;
    if(!response.ok || !["demo","local","setup"].includes(mode)) throw Error();
    $("#reconnect").hidden = true;
    badge.className = mode;
    const setup = mode === "setup";
    $("#setup").hidden = !setup;
    $(".stage").hidden = $("#sidebar").hidden = $("#openNav").hidden = $("#notice").hidden = setup;
    if (setup) {
      menu(false);
      $("#title").textContent = "Prawn";
      if (showSetup(data)) delay = 1000;
      return;
    }
    $("#title").textContent = active.messages[0]?.content || "New chat";
    badge.textContent = mode==="demo" ? "Demo mode" : ("Local · " + model + (accelerator ? " · " + accelerator : ""));
    $("#notice").textContent = mode==="demo" ? "Demo only · Replies are scripted. No AI model is running." : "Check important answers against your course materials.";
    $("#subtitle").textContent = mode==="demo" ? "Try an example below to explore this demo." : "Ask a question or start with an example.";
    if (!ready) {
      ready = true;
      controls();
      input.focus();
    }
  } catch {
    delay = 5000;
    $("#reconnect").hidden = false;
    badge.textContent = "Disconnected";
    ready = false;
    controls();
  } finally {
    checking = false;
    timer = setTimeout(statusCheck,delay);
  }
}
$("#retry").onclick = send;
$("#reconnect").onclick = statusCheck;
select();
statusCheck();
