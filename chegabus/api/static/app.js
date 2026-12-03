"use strict";
const $ = (id) => document.getElementById(id);
const LOT = {"Baixa": "▁ Lotação baixa", "Média": "▃ Lotação média", "Alta": "▇ Lotação alta"}; // ícone + texto (não depende de cor)
let current = null, timer = null;

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok && r.status !== 404) throw new Error(r.status);
  return r.json();
}
function esc(s) { const d = document.createElement("div"); d.textContent = s ?? ""; return d.innerHTML; }

function showStops(res) {
  $("msg").textContent = res.mensagem || "";
  $("stops").innerHTML = res.paradas.map(p =>
    `<li><button class="stop" data-id="${esc(p.stop_id)}" data-name="${esc(p.nome)}">${esc(p.nome)}<br>
     <span class="small">Parada ${esc(p.codigo)}${p.distancia_m != null ? " · " + Math.round(p.distancia_m) + " m" : ""}</span></button></li>`).join("");
}
async function buscar() {
  const q = $("q").value.trim();
  if (!q) return;
  try { showStops(await api("/paradas?q=" + encodeURIComponent(q))); }
  catch { $("msg").textContent = "Sem conexão. Tente novamente."; }
}
function geo() {
  if (!navigator.geolocation) { $("msg").textContent = "Localização indisponível. Use a busca por endereço ou número."; return; }
  navigator.geolocation.getCurrentPosition(async (pos) => {
    // POST: a coordenada não vai em URL/log e é descartada pelo servidor
    showStops(await api("/paradas/proximas", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({lat: pos.coords.latitude, lon: pos.coords.longitude})}));
  }, () => { $("msg").textContent = "Permissão negada. Use a busca por endereço ou número da parada."; });
}
async function loadStop(id, name) {
  current = {id, name};
  $("detail").hidden = false; $("stopName").textContent = name;
  const l = await api(`/paradas/${id}/linhas`);
  $("lines").textContent = "Linhas: " + [...new Set(l.linhas.map(x => x.linha))].join(", ");
  await refresh();
  clearInterval(timer); timer = setInterval(refresh, 20000);   // atualiza sem recarregar a página
}
async function refresh() {
  if (!current) return;
  let r;
  try { r = await api(`/paradas/${current.id}/previsoes`); localStorage.setItem("last", JSON.stringify(r)); }
  catch { const c = localStorage.getItem("last"); if (!c) return; r = JSON.parse(c); $("updated").textContent = "Offline: última consulta salva."; }
  $("fallback").hidden = r.modo !== "horario_programado";
  $("preds").innerHTML = r.previsoes.map((p, i) => {
    const rt = p.tempo_real;
    const eta = rt ? `cerca de ${Math.round(p.eta_min)} min, entre ${Math.round(p.intervalo_min[0])} e ${Math.round(p.intervalo_min[1])}`
                   : `programado em ${Math.round(p.eta_min)} min`;
    return `<li class="${rt ? "" : "sched"} ${p.confianca === "baixa" ? "low" : ""}">
      <div><b>Linha ${esc(p.linha)}</b> ${rt ? "" : "· <span class='small'>Horário programado</span>"}</div>
      <div class="eta">${eta}</div>
      ${rt ? `<div>${LOT[p.lotacao] || ""}${p.confianca === "baixa" ? " · baixa confiabilidade" : ""}</div>
      <div class="fb" data-pid="${esc(p.prediction_id)}" data-line="${esc(p.linha)}">
        <button type="button" data-ok="1">Previsão correta</button><button type="button" data-ok="0">Previsão incorreta</button></div>` : ""}</li>`;
  }).join("") || "<li>Nenhum ônibus previsto no momento.</li>";
  if (!$("updated").textContent.startsWith("Offline")) $("updated").textContent = "Atualizado às " + new Date().toLocaleTimeString("pt-BR");
}
async function feedback(btn) {
  const box = btn.parentElement;
  const body = {prediction_id: box.dataset.pid, linha: box.dataset.line, correta: btn.dataset.ok === "1", tipo: "eta"};
  box.querySelectorAll("button").forEach(b => b.disabled = true);       // desabilita após o envio
  try { await api("/feedback", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
        box.insertAdjacentHTML("beforeend", "<span role='status'>Obrigado!</span>"); }
  catch { box.querySelectorAll("button").forEach(b => b.disabled = false); }
}

$("btnBuscar").onclick = buscar;
$("q").onkeydown = (e) => { if (e.key === "Enter") buscar(); };
$("btnGeo").onclick = geo;
$("stops").onclick = (e) => { const b = e.target.closest(".stop"); if (b) loadStop(b.dataset.id, b.dataset.name); };
$("preds").onclick = (e) => { const b = e.target.closest(".fb button"); if (b) feedback(b); };
$("aiBadge").onclick = () => { const t = $("aiTip"); t.hidden = !t.hidden; $("aiBadge").setAttribute("aria-expanded", String(!t.hidden)); };
$("aboutLink").onclick = async (e) => { e.preventDefault(); const s = await api("/sobre"); alert(s.fonte + "\n\n" + s.metodologia + "\n\n" + s.privacidade); };
if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js");
