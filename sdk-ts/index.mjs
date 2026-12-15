/**
 * OpenEdith & OpenEvolve TypeScript / JavaScript SDK (Node 18+ zero-dependency fetch client)
 */

export class OpenEdithClient {
  constructor(options = {}) {
    this.baseUrl = (options.baseUrl || process.env.OPEN_EDITH_URL || "http://127.0.0.1:8420").replace(/\/+$/, "");
    this.apiKey = options.apiKey || process.env.EVOLVE_API_KEY || "oe_dev_local_key";

    this.decisions = {
      create: async ({
        input,
        questions,
        model = "edith-1.1",
        service_tier = "default",
        background = false,
        zdr = false,
        bypassCache = false,
        usageDetail = false,
      }) => {
        const extraHeaders = {};
        if (zdr) extraHeaders["x-edith-zdr"] = "true";
        if (bypassCache) extraHeaders["x-edith-cache"] = "bypass";
        if (usageDetail) extraHeaders["x-edith-usage-detail"] = "true";
        const data = await this._request("POST", "/v1/decisions", {
          model,
          input,
          questions,
          service_tier,
          background,
        }, extraHeaders);
        if (data && (data.error || data.http_status)) {
          throw new Error(`Edith keepalive error: ${JSON.stringify(data)}`);
        }
        return data;
      },
      waitJob: async (jobId, pollMs = 250) => {
        while (true) {
          const res = await fetch(`${this.baseUrl}/v1/jobs/${jobId}`, {
            headers: { Authorization: `Bearer ${this.apiKey}` },
          });
          if (res.status === 202) {
            await new Promise((r) => setTimeout(r, pollMs));
            continue;
          }
          if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
          return await res.json();
        }
      },
    };

    this.datasets = {
      list: async () => (await this._request("GET", "/api/v1/datasets")).datasets,
      get: async (id) => await this._request("GET", `/api/v1/datasets/${id}`),
      publish: async ({ directory, name, version, visibility = "private", runEnvcheck = true }) =>
        await this._request("POST", "/api/v1/datasets/publish", {
          directory,
          name,
          version,
          visibility,
          run_envcheck: runEnvcheck,
        }),
      envcheck: async (id) => await this._request("POST", `/api/v1/datasets/${id}/envcheck`),
      keepVerified: async (id) => await this._request("POST", `/api/v1/datasets/${id}/keep-verified`),
    };

    this.jobs = {
      list: async () => (await this._request("GET", "/api/v1/jobs")).jobs,
      start: async (opts) => {
        let dataset = opts.dataset;
        let task_names = opts.task_names;
        if (!dataset && Array.isArray(opts.datasets) && opts.datasets.length > 0) {
          const d0 = opts.datasets[0];
          dataset = d0.version ? `${d0.name}@${d0.version}` : d0.name;
          task_names = d0.task_names;
        }
        return await this._request("POST", "/api/v1/jobs", {
          dataset,
          task_names,
          agents: opts.agents || [{ name: "claude" }],
          name: opts.name,
          only_verified: opts.only_verified ?? true,
          sandbox_provider: opts.sandbox_provider ?? "local",
          n_attempts: opts.n_attempts ?? 1,
          n_concurrent: opts.n_concurrent_trials ?? 4,
          max_trial_spend_usd: opts.max_trial_spend_usd ?? 2.0,
          tracecheck_enabled: opts.tracecheck_enabled ?? true,
        });
      },
      get: async (jobId) => await this._request("GET", `/api/v1/jobs/${jobId}`),
      analyze: async (jobId) => await this._request("POST", `/api/v1/jobs/${jobId}/analyze`),
    };

    this.trials = {
      list: async (flaggedOnly = false) =>
        (await this._request("GET", `/api/v1/trials?flagged_only=${flaggedOnly}`)).trials,
      get: async (trialId) => await this._request("GET", `/api/v1/trials/${trialId}`),
    };

    this.sql = {
      schema: async () => (await this._request("GET", "/api/v1/sql/schema")).tables,
      query: async (query, jobId = null) =>
        await this._request("POST", "/api/v1/sql/query", { query, job_id: jobId }),
    };

    this.chats = {
      ask: async (question, jobId = null) =>
        await this._request("POST", "/api/v1/chats", { question, job_id: jobId }),
    };
  }

  async meta() {
    return await this._request("GET", "/api/v1/meta");
  }

  async _request(method, path, body = undefined, extraHeaders = {}) {
    const res = await fetch(`${this.baseUrl}${path}`, {
      method,
      headers: {
        Authorization: `Bearer ${this.apiKey}`,
        "Content-Type": "application/json",
        ...extraHeaders,
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data?.error?.message || data?.detail || `HTTP ${res.status}`);
    }
    return data;
  }

  close() {}
}

export const EvolveClient = OpenEdithClient;

export class Swarm {
  async map(items, fn) {
    return await Promise.all(items.map((item, idx) => fn(item, idx)));
  }
  async filter(items, predFn) {
    const flags = await this.map(items, predFn);
    return items.filter((_, i) => Boolean(flags[i]));
  }
  async reduce(items, reduceFn) {
    return await reduceFn(items);
  }
  async bestOf(n, candidateFn, scoreFn) {
    const candidates = await Promise.all(Array.from({ length: n }, (_, i) => candidateFn(i)));
    let best = candidates[0];
    let bestScore = -Infinity;
    for (const c of candidates) {
      const s = await scoreFn(c);
      if (s > bestScore) {
        bestScore = s;
        best = c;
      }
    }
    return best;
  }
}

export class Pipeline {
  constructor(stages = []) {
    this.stages = stages;
  }
  add(fn) {
    this.stages.push(fn);
    return this;
  }
  async run(input) {
    let val = input;
    for (const stage of this.stages) {
      val = await stage(val);
    }
    return val;
  }
}
