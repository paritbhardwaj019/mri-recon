const LINK = "underline decoration-neutral-600 underline-offset-2 hover:decoration-neutral-300";

const FACTS: [string, string][] = [
  ["183", "healthy volunteers in M4Raw"],
  ["120", "people taught the AI (360 scans, 6,480 slices)"],
  ["8", "people held back to pick the best training round"],
  ["30", "people kept for testing only: the 90 scans below"],
];

export function DataSource() {
  return (
    <section className="mt-8 rounded-lg border border-neutral-800 p-6">
      <h2 className="font-medium">What the AI was trained on</h2>
      <p className="mt-2 max-w-3xl text-sm text-neutral-400">
        Raw scanner data (k-space, before it becomes a picture) from{" "}
        <a className={LINK} href="https://doi.org/10.1038/s41597-023-02181-4" target="_blank" rel="noreferrer">
          M4Raw
        </a>
        , a public dataset from the University of Hong Kong (Lyu et al., <i>Scientific Data</i>, 2023). Brain scans in
        T1, T2 and FLAIR, taken on a 0.3 T low-field scanner with 4 receiver coils. We downloaded it from its{" "}
        <a className={LINK} href="https://huggingface.co/datasets/mylyu/M4Raw_brain" target="_blank" rel="noreferrer">
          Hugging Face copy
        </a>{" "}
        (the original is on{" "}
        <a className={LINK} href="https://doi.org/10.5281/zenodo.8056074" target="_blank" rel="noreferrer">
          Zenodo
        </a>
        ), checked every file against its published checksum, and used it under the CC BY 4.0 licence.
      </p>

      <dl className="mt-5 grid grid-cols-2 gap-4 md:grid-cols-4">
        {FACTS.map(([number, text]) => (
          <div key={text}>
            <dt className="font-mono text-2xl">{number}</dt>
            <dd className="text-sm text-neutral-400">{text}</dd>
          </div>
        ))}
      </dl>

      <p className="mt-5 max-w-3xl text-sm text-neutral-400">
        The split is by person, not by scan, so no one in the test set was ever seen during training. Each training
        slice got a new random set of skipped lines at 4x, 8x or 10x. Both models were trained on one MacBook (Apple
        M3): U-Net for 8 rounds, VarNet for 6. Limits: everyone is healthy and every scan comes from the same
        low-field scanner, so results may not carry over to patients or other machines.
      </p>
    </section>
  );
}
