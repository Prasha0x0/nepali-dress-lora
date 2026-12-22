document.addEventListener("click", async (event) => {
  if (!(event.target instanceof Element)) return;
  const button = event.target.closest('button[data-copy="#bibtex"]');
  const citation = document.getElementById("bibtex");
  const status = document.querySelector(".paper-copy-status");
  if (!button || !citation || !status) return;

  try {
    await navigator.clipboard.writeText(citation.textContent || "");
    status.textContent = "Citation copied.";
  } catch {
    const selection = window.getSelection();
    if (selection) {
      const range = document.createRange();
      range.selectNodeContents(citation);
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = "Citation selected. Use your device’s copy command.";
    } else {
      status.textContent = "Select the citation and use your device’s copy command.";
    }
  }
});
