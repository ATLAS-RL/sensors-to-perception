(function () {
  var el = document.getElementById('live-log');
  if (!el) return;
  var url = el.dataset.sseUrl;
  if (!url || typeof EventSource === 'undefined') return;

  var es = new EventSource(url);

  es.onmessage = function (e) {
    var nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    // Always use textContent; the server escapes but this is defence in depth
    // and keeps log lines from being interpreted as HTML by the DOM.
    el.appendChild(document.createTextNode(e.data + '\n'));
    if (nearBottom) el.scrollTop = el.scrollHeight;
  };

  es.onerror = function () {
    if (es.readyState === EventSource.CLOSED) {
      var note = document.createElement('span');
      note.className = 'muted';
      note.textContent = '\n(stream closed)\n';
      el.appendChild(note);
    }
  };
})();
