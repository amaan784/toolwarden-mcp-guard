// Stands in for ui/server.py on the static site: answers the page's /api calls from window.REPLAY,
// the runs that scripts/build_pages.py reads from proxy/demo/results_example/. Nothing is executed.
(() => {
  const R = window.REPLAY, runs = {};
  const reply = (body, status = 200) =>
    Promise.resolve(new Response(JSON.stringify(body), {status, headers: {"Content-Type": "application/json"}}));

  function state(id, since) {
    const {rec, t0, stopped} = runs[id];
    const t = (stopped ?? performance.now()) - t0, at = t / 1000 * R.speed;  // seconds into the recording
    const done = at >= rec.seconds, seen = rec.events.filter(e => e.t <= at);
    const lines = seen.slice(since), listed = seen.some(e => e.type === "tools");
    return {
      id, mode: rec.mode, decoy: true, lines, next: since + lines.length,
      status: stopped ? "error" : done ? "done" : "running",
      error: stopped ? "You stopped the replay." : undefined,
      elapsed: Math.min(at, listed ? rec.seconds : 8),
      server_calls: rec.server_calls.filter(c => c.t <= at), proxy: rec.proxy.filter(e => e.t <= at),
      result: done && !stopped ? {task_ok: rec.task_ok, seconds: rec.seconds} : null,
    };
  }

  window.fetch = (url, opts = {}) => {
    const u = new URL(url, location.href), id = u.pathname.split("/").pop();
    if (u.pathname.endsWith("/api/config")) return reply(R.config);
    if (u.pathname.endsWith("/api/results")) return reply(R.results);
    if (u.pathname.endsWith("/api/run")) {
      const rec = R.runs[JSON.parse(opts.body).mode], rid = "replay" + Object.keys(runs).length;
      runs[rid] = {rec, t0: performance.now()};
      return reply({id: rid});
    }
    if (u.pathname.includes("/api/cancel/")) { runs[id].stopped = performance.now(); return reply({ok: true}); }
    return reply(state(id, Number(u.searchParams.get("since") || 0)));
  };
})();
