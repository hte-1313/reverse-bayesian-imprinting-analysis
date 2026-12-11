
/**
 * RBIA mathematical rendering configuration.
 *
 * Enables MathJax typesetting throughout the scientific
 * documentation website, including inline mathematics,
 * display equations and formal mathematical derivations.
 */

window.MathJax = {
    tex: {
        inlineMath: [
            ["\\(", "\\)"],
            ["$", "$"]
        ],

        displayMath: [
            ["\\[", "\\]"],
            ["$$", "$$"]
        ],

        processEscapes: true,
        processEnvironments: true,
        processRefs: true,

        tags: "none"
    },

    options: {
        ignoreHtmlClass: ".*|",
        processHtmlClass: "arithmatex"
    },

    chtml: {
        scale: 1,
        matchFontHeight: true,
        displayAlign: "center",
        displayIndent: "0"
    }
};

/**
 * Re-render mathematical expressions after navigation
 * when Material for MkDocs instant loading is enabled.
 */

if (typeof document$ !== "undefined") {
    document$.subscribe(() => {
        if (
            window.MathJax &&
            typeof window.MathJax.typesetPromise === "function"
        ) {
            window.MathJax.typesetClear();

            window.MathJax.typesetPromise().catch((error) => {
                console.error(
                    "RBIA mathematical rendering error:",
                    error
                );
            });
        }
    });
}
