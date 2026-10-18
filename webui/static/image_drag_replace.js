// Drop a new image onto a gr.Image that already holds one.
//
// Gradio's image input ignores a drop while it shows an image: the old
// one gets cleared but the new one never loads. On dragover this clicks
// the component's own "Remove Image" button first, so the drop lands on
// an empty upload zone. Adapted from Forge Neo's
// javascript/imageDragAndDrop.js (AGPL-3.0, AUTOMATIC1111 / lllyasviel /
// Haoming02).
//
// One delegated listener on document instead of one per element: Gradio
// remounts a tab's components when it is switched back to, which would
// drop a listener attached to the element itself.
(function () {
    // elem_ids of the gr.Image components to patch.
    const IMAGE_IDS = ["single_image"];

    document.addEventListener("dragover", (e) => {
        const types = e.dataTransfer ? Array.from(e.dataTransfer.types) : [];
        // "Files" = from Explorer; the other two = an image dragged out of a browser tab.
        if (!types.some((t) => t === "Files" || t === "text/uri-list" || t === "text/html")) return;

        const target = e.target instanceof Element ? e.target : null;
        const gradioImage = target && target.closest(IMAGE_IDS.map((id) => "#" + id).join(","));
        if (!gradioImage) return;

        const removeButton = gradioImage.querySelector('button[aria-label="Remove Image"]');
        if (removeButton) removeButton.click();
    }, true);
})();
