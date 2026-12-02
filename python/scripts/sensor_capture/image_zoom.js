function mountImageZoom(content, image) {
    const viewport = document.createElement('div');
    viewport.style.cssText = 'overflow:auto;max-height:70vh;touch-action:pan-x pan-y;background:#080e15;border-radius:6px';
    const caption = document.createElement('p');
    caption.style.cssText = 'text-align:center;font-size:12px;margin:4px 0;color:#a9bacb';
    content.before(viewport);
    viewport.append(content);
    viewport.after(caption);
    content.style.cssText += ';display:block;position:relative;max-width:none;margin:0 auto';
    image.style.cssText += ';display:block;width:100%;height:auto;max-width:none;max-height:none;margin:0 auto';
    let scale = 1;
    function fitWidth() {
        return Math.min(viewport.clientWidth,
            viewport.clientHeight ? window.innerHeight * 0.68 * image.naturalWidth / image.naturalHeight : Infinity,
            image.naturalWidth);
    }
    function layout() {
        if (image.naturalWidth && viewport.clientWidth) {
            content.style.width = fitWidth() * scale + 'px';
        }
        caption.textContent = 'Alt + 滚轮缩放 · ' + Math.round(scale * 100) + '%';
        viewport.style.cursor = scale > 1 ? 'grab' : 'zoom-in';
    }
    function change(next, x = viewport.clientWidth / 2, y = viewport.clientHeight / 2) {
        const old = scale;
        const box = viewport.getBoundingClientRect();
        const prior = content.getBoundingClientRect();
        const dx = x + box.left - prior.left;
        const dy = y + box.top - prior.top;
        scale = Math.max(1, Math.min(8, next));
        if (scale === old) return;
        layout();
        const nextBox = content.getBoundingClientRect();
        viewport.scrollLeft += dx * scale / old + nextBox.left - box.left - x;
        viewport.scrollTop += dy * scale / old + nextBox.top - box.top - y;
    }
    viewport.addEventListener('wheel', event => {
        if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
                !event.deltaY || !image.naturalWidth) return;
        event.preventDefault();
        const box = viewport.getBoundingClientRect();
        change(scale * (event.deltaY < 0 ? 1.15 : 1 / 1.15),
            event.clientX - box.left, event.clientY - box.top);
    }, {passive: false});
    image.draggable = false;
    let drag;
    viewport.addEventListener('pointerdown', event => {
        if (event.pointerType !== 'mouse' || event.button !== 0 || scale === 1) return;
        drag = [event.clientX, event.clientY, viewport.scrollLeft, viewport.scrollTop];
        viewport.setPointerCapture(event.pointerId);
    });
    viewport.addEventListener('pointermove', event => {
        if (!drag) return;
        viewport.scrollLeft = drag[2] - (event.clientX - drag[0]);
        viewport.scrollTop = drag[3] - (event.clientY - drag[1]);
    });
    viewport.addEventListener('lostpointercapture', () => { drag = null; });
    image.addEventListener('load', layout);
    const observer = new ResizeObserver(layout);
    observer.observe(viewport);
    layout();
    return () => observer.disconnect();
}

function bindCaptureShortcuts(save, next, previous, train, validation) {
    const buttons = {Space: save, KeyN: next, KeyP: previous, KeyT: train, KeyV: validation};
    const activate = code => {
        const button = buttons[code];
        if (!button || button.disabled || button.hidden) return false;
        button.click();
        return true;
    };
    document.addEventListener('keydown', event => {
        if (event.repeat || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
                event.target.closest?.('input, textarea, select, [contenteditable]')) return;
        if (activate(event.code)) event.preventDefault();
    });
    window.addEventListener('message', event => {
        if (window.parent !== window && event.source === window.parent &&
                event.data?.type === 'calibration-capture-shortcut') activate(event.data.code);
    });
}
