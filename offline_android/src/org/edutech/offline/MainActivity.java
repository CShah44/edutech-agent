package org.edutech.offline;

import android.app.Activity;
import android.graphics.Color;
import android.os.Bundle;
import android.util.AtomicFile;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.net.HttpURLConnection;
import java.net.Proxy;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.json.JSONObject;

public final class MainActivity extends Activity {
    private static final String PAGE = "file:///android_asset/index.html";
    private static final String BENCHMARK = "benchmark";
    private static final String VALIDATION = "validation";
    private final ExecutorService inference = Executors.newSingleThreadExecutor();

    @Override
    public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().setStatusBarColor(Color.rgb(17, 44, 38));
        getWindow().setNavigationBarColor(Color.rgb(247, 245, 237));
        getWindow().getDecorView().setSystemUiVisibility(android.view.View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR);

        WebView view = new WebView(this);
        view.setBackgroundColor(Color.rgb(247, 245, 237));
        view.getSettings().setJavaScriptEnabled(true);
        view.getSettings().setBlockNetworkLoads(true);
        view.getSettings().setAllowFileAccess(false);
        view.getSettings().setAllowContentAccess(false);
        view.addJavascriptInterface(new LocalInference(view), "Device");
        view.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView webView, WebResourceRequest request) {
                return true;
            }

            @Override
            public WebResourceResponse shouldInterceptRequest(WebView webView, WebResourceRequest request) {
                String url = request.getUrl().toString();
                if (url.equals(PAGE) || url.equals("file:///android_asset/workflow.js")
                        || url.equals("file:///android_asset/sources.js")
                        || url.equals("file:///android_asset/benchmark.js")
                        || url.equals("file:///android_asset/validation.js")) {
                    return null;
                }
                return new WebResourceResponse("text/plain", "UTF-8", 403, "Blocked",
                    java.util.Collections.emptyMap(), new ByteArrayInputStream(new byte[0]));
            }

            @Override
            public void onPageFinished(WebView webView, String url) {
                if (!PAGE.equals(url)) return;
                if (getIntent().getBooleanExtra(VALIDATION, false)) {
                    webView.evaluateJavascript("runValidation()", null);
                } else if (getIntent().getBooleanExtra(BENCHMARK, false)) {
                    webView.evaluateJavascript("runBenchmark()", null);
                } else if (getIntent().getBooleanExtra("pilot", false)) {
                    webView.evaluateJavascript("runPilot()", null);
                }
            }
        });
        setContentView(view);
        view.loadUrl(PAGE);
    }

    @Override
    protected void onDestroy() {
        inference.shutdownNow();
        super.onDestroy();
    }

    private final class LocalInference {
        private final WebView view;

        LocalInference(WebView view) {
            this.view = view;
        }

        @JavascriptInterface
        public void complete(int id, String body) {
            if (inference.isShutdown()) return;
            inference.execute(() -> {
                String result = requestCompletion(body);
                view.post(() -> {
                    if (!isDestroyed()) {
                        view.evaluateJavascript(
                            "receiveCompletion(" + id + "," + JSONObject.quote(result) + ")", null);
                    }
                });
            });
        }

        private String requestCompletion(String body) {
            HttpURLConnection connection = null;
            try {
                URL endpoint = new URL("http://127.0.0.1:8080/v1/chat/completions");
                connection = (HttpURLConnection) endpoint.openConnection(Proxy.NO_PROXY);
                connection.setInstanceFollowRedirects(false);
                connection.setRequestMethod("POST");
                connection.setConnectTimeout(3000);
                connection.setReadTimeout(120000);
                connection.setRequestProperty("Content-Type", "application/json");
                connection.setDoOutput(true);
                try (var request = connection.getOutputStream()) {
                    request.write(body.getBytes(StandardCharsets.UTF_8));
                }
                if (connection.getResponseCode() != 200) {
                    return "{\"error\":\"The local model could not complete this request.\"}";
                }
                try (var response = connection.getInputStream()) {
                    var buffer = new ByteArrayOutputStream();
                    byte[] chunk = new byte[4096];
                    int count;
                    while ((count = response.read(chunk)) != -1) {
                        buffer.write(chunk, 0, count);
                    }
                    return new String(buffer.toByteArray(), StandardCharsets.UTF_8);
                }
            } catch (Exception error) {
                return "{\"error\":\"The local model is unavailable. Start llama-server on this Android device and retry.\"}";
            } finally {
                if (connection != null) connection.disconnect();
            }
        }

        @JavascriptInterface
        public String readBenchmark() {
            String filename = resultsFilename();
            if (filename == null) return "null";
            AtomicFile file = new AtomicFile(new File(getFilesDir(), filename));
            try {
                return new String(file.readFully(), StandardCharsets.UTF_8);
            } catch (java.io.IOException error) {
                return "null";
            }
        }

        private String resultsFilename() {
            if (getIntent().getBooleanExtra(VALIDATION, false)) return "validation.json";
            if (getIntent().getBooleanExtra(BENCHMARK, false)) return "benchmark.json";
            if (getIntent().getBooleanExtra("pilot", false)) return "pilot.json";
            return null;
        }

        @JavascriptInterface
        public void savePilot(String payload) {
            String filename = resultsFilename();
            if (filename == null) return;
            AtomicFile file = new AtomicFile(new File(getFilesDir(), filename));
            FileOutputStream output = null;
            try {
                output = file.startWrite();
                output.write(payload.getBytes(StandardCharsets.UTF_8));
                file.finishWrite(output);
            } catch (Exception error) {
                if (output != null) file.failWrite(output);
                android.util.Log.e("EduTech", "Could not save pilot", error);
            }
        }
    }
}
