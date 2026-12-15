export type Question =
  | { type: "predicate"; name?: string; instructions: string }
  | { type: "choice"; name?: string; instructions: string; choices: Array<{ value: string | boolean; description?: string }> }
  | { type: "score"; name?: string; instructions: string; levels: Array<{ label: string; description?: string }> };

export interface DecisionResponse {
  id: string;
  object: "decision";
  model: string;
  service_tier: "default" | "flex";
  answers: Array<Record<string, any>>;
  usage: { input_tokens: number; output_tokens: number; total_tokens: number };
}

export declare class OpenEdithClient {
  baseUrl: string;
  apiKey: string;
  constructor(options?: { baseUrl?: string; apiKey?: string });
  meta(): Promise<Record<string, any>>;
  decisions: {
    create(params: {
      input: any;
      questions: Question[];
      model?: string;
      service_tier?: "default" | "flex";
      background?: boolean;
      zdr?: boolean;
      bypassCache?: boolean;
      usageDetail?: boolean;
    }): Promise<DecisionResponse>;
    waitJob(jobId: string, pollMs?: number): Promise<DecisionResponse>;
  };
  datasets: Record<string, (...args: any[]) => Promise<any>>;
  jobs: Record<string, (...args: any[]) => Promise<any>>;
  trials: Record<string, (...args: any[]) => Promise<any>>;
  sql: { schema(): Promise<any[]>; query(sql: string, jobId?: string | null): Promise<any> };
  chats: { ask(question: string, jobId?: string | null): Promise<any> };
  close(): void;
}

export declare const EvolveClient: typeof OpenEdithClient;
export declare class Swarm {
  map<T, R>(items: T[], fn: (item: T, idx: number) => Promise<R> | R): Promise<R[]>;
  filter<T>(items: T[], predFn: (item: T, idx: number) => Promise<boolean> | boolean): Promise<T[]>;
  reduce<T, R>(items: T[], reduceFn: (items: T[]) => Promise<R> | R): Promise<R>;
  bestOf<R>(n: number, candidateFn: (i: number) => Promise<R> | R, scoreFn: (c: R) => Promise<number> | number): Promise<R>;
}
export declare class Pipeline {
  constructor(stages?: Array<(val: any) => any>);
  add(fn: (val: any) => any): this;
  run<T = any>(input: any): Promise<T>;
}
