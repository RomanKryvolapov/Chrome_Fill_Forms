import com.google.gson.GsonBuilder
import com.microsoft.playwright.*
import com.microsoft.playwright.options.LoadState
import dev.langchain4j.data.message.ImageContent
import dev.langchain4j.data.message.TextContent
import dev.langchain4j.model.openai.OpenAiChatModel
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.http.client.jdk.JdkHttpClientBuilder
import dev.langchain4j.model.chat.listener.ChatModelErrorContext
import dev.langchain4j.model.chat.listener.ChatModelListener
import dev.langchain4j.model.chat.listener.ChatModelRequestContext
import dev.langchain4j.model.chat.listener.ChatModelResponseContext
import dev.langchain4j.model.input.Prompt
import org.slf4j.LoggerFactory
import java.awt.Image
import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.charset.Charset
import java.time.Duration
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.*
import javax.imageio.ImageIO

val CANDIDATE_INFO_TEXT = """
Name: Roman Kryvolapov
Email Address and Retype Email Address: roman.kryvolapov@gmail.com 
Phone: +359877565213.
LinkedIn: https://www.linkedin.com/in/roman-kryvolapov
GitHub: https://github.com/RomanKryvolapov
Telegram: https://t.me/RomanKryvolapov
Other website:  https://romankryvolapov.com
Gender: Male
Current location: Sofia, Bulgaria
Possible start date: Right away
Discovered via: LinkedIn
Cover letter: Hello, I am interested in this work.
""".trimIndent()

class ChatLogger : ChatModelListener {

    override fun onRequest(request: ChatModelRequestContext) {
        log.debug("ON_LLM_START")
    }

    override fun onResponse(response: ChatModelResponseContext) {
        log.debug("ON_LLM_END")
    }

    override fun onError(context: ChatModelErrorContext) {
        log.debug("ON_LLM_ERROR:")
        log.debug(context.error().message)
    }

}

data class ElementMetadata(
    val id: Int,
    val tag: String,
    val name: String,
    val pageElementId: String,
    val placeholder: String,
    val type: String,
    val label: String
)

private val log = LoggerFactory.getLogger("Logger")

fun main() {
    log.debug("main")
    log.debug("JVM Encoding: " + Charset.defaultCharset().displayName())
    val playwright = Playwright.create()
    val browser = playwright.chromium().connectOverCDP("http://127.0.0.1:9222")
    val httpClientBuilder = java.net.http.HttpClient.newBuilder()
        .connectTimeout(Duration.ofSeconds(10))
        .version(java.net.http.HttpClient.Version.HTTP_1_1)
    val jdkClientBuilder = JdkHttpClientBuilder()
        .httpClientBuilder(httpClientBuilder)
        .connectTimeout(Duration.ofSeconds(10))
        .readTimeout(Duration.ofSeconds(90))
    browser.contexts().forEach { context ->
        context.pages().forEachIndexed { tabIndex, page ->
            log.debug("Tab: ${tabIndex + 1} : ${page.url()}")
            try {
                val metaList: List<Pair<ElementHandle, ElementMetadata>> = collectElementsMetadata(page)
                val elements = metaList.map { it.second }
                log.debug("Elements size: ${metaList.size}")
                val gson = GsonBuilder().setPrettyPrinting().create()
                val json = gson.toJson(elements)
                log.debug("Elements: $json")
                val screenshotBase64 = takeScreenshotBase64(page, tabIndex + 1)
                log.debug("Screenshot ready")
                val promptText = buildPrompt(json)
                val prompt = Prompt.from(promptText)
                val result = generateAutofillJsonFromLmStudio(
                    baseUrl = "http://localhost:1234",
                    model = "google/gemma-3-4b-it",
                    prompt = prompt,
                    screenshotBase64 = screenshotBase64,
                    jdkClientBuilder = jdkClientBuilder
                )
                val jsonResponse = result.getOrNull()?.let { cleanJson(it) } ?: ""
                log.debug("LLM response ready")
                if (jsonResponse.isNotBlank()) {
                    val map = parseJsonAsMap(jsonResponse)
                    fillByKeys(map, metaList)
                } else {
                    log.debug("LLM returned empty JSON")
                }
            } catch (e: Exception) {
                log.debug("Error: ${e.message}")
            }
        }
    }
    browser.close()
}

fun generateAutofillJsonFromLmStudio(
    baseUrl: String,
    model: String,
    prompt: Prompt,
    screenshotBase64: String,
    jdkClientBuilder: JdkHttpClientBuilder
): Result<String> {
    val url = "$baseUrl/v1"
    log.debug("Generate autofill JSON\nmodel: $model\nprompt length: ${prompt.text().length}")
    return try {
        val chatModel = OpenAiChatModel.builder()
            .httpClientBuilder(jdkClientBuilder)
            .baseUrl(url)
            .apiKey("lm-studio")
            .modelName(model)
            .timeout(Duration.ofSeconds(90))
            .listeners(listOf(ChatLogger()))
            .build()
        val message = UserMessage.from(
            listOf(
                TextContent.from(prompt.text()),
                ImageContent.from(screenshotBase64)
            )
        )
        val response = chatModel.chat(message)
        Result.success(response.aiMessage().text())
    } catch (e: Exception) {
        log.debug("Error generating autofill JSON: ${e.message}")
        Result.failure(e)
    }
}

fun collectElementsMetadata(page: Page): List<Pair<ElementHandle, ElementMetadata>> {
    val selector = "input, select, textarea, [contenteditable='true']"
    return page.querySelectorAll(selector)
        .filter { it.isVisible }
        .mapIndexed { index, el ->
            val label = el.evaluate("""
    (e) => {
        const id = e.id;
        const lbl = id ? document.querySelector("label[for='" + id + "']") : null;
        if (lbl) return lbl.innerText.trim();
        const wrap = e.closest('label');
        if (wrap) return wrap.innerText.trim();

        // Try preceding div/span with text
        const prev = e.previousElementSibling;
        if (prev && (prev.tagName === 'DIV' || prev.tagName === 'SPAN')) {
            const text = prev.innerText.trim();
            if (text && text.length > 0) return text;
        }

        // Try closest parent with readable text
        const parent = e.closest('.form-group, .field, .form-row');
        if (parent) {
            const candidates = parent.querySelectorAll('label, div, span, p');
            for (const c of candidates) {
                const text = c.innerText.trim();
                if (text && text.length > 0) return text;
            }
        }

        return e.getAttribute('aria-label') || '';
    }
""".trimIndent()) as String
            Pair(
                el,
                ElementMetadata(
                    id = index,
                    tag = el.evaluate("e => e.tagName.toLowerCase()") as String,
                    name = el.getAttribute("name") ?: "",
                    pageElementId = el.getAttribute("id") ?: "",
                    placeholder = el.getAttribute("placeholder") ?: "",
                    type = el.getAttribute("type") ?: "",
                    label = label
                )
            )
        }
}

fun parseJsonAsMap(json: String): Map<String, String> {
    val result = mutableMapOf<String, String>()
    try {
        val regex = Regex("\"(\\d+)\"\\s*:\\s*\"(.*?)\"")
        for (match in regex.findAll(json)) {
            val key = match.groupValues.getOrNull(1) ?: continue
            val value = match.groupValues.getOrNull(2) ?: continue
            if (value.isBlank()) {
                log.debug("Empty value for key: $key")
                continue
            }
            if (key in result) {
                log.debug("Duplicate key ignored: $key")
                continue
            }
            result[key] = value
        }
    } catch (e: Exception) {
        log.debug("Failed to parse JSON: ${e.message}")
    }
    return result
}

fun buildPrompt(elementsJson: String): String {
    return """
You are an assistant that fills out job application forms on websites.

You will receive:
1. A full-page screenshot of the form (image)
2. A JSON array of all interactive fields on the page. Each field has:
   - "id": unique integer identifier (use only this for filling)
   - "tag": HTML tag (e.g., input, textarea)
   - "name": HTML name attribute
   - "pageElementId": HTML id attribute
   - "placeholder": input placeholder
   - "type": input type (text, checkbox, etc.)
   - "label": associated visible label text (if any)

Your task:
- Read the fields and their metadata to determine what should be filled.
- Use the `label`, `name`, `type`, and `placeholder` to understand the meaning of each field.
- Fill only the fields you are confident about.
- Use the candidate profile below to fill in correct values.
- **Use only the `id` field as the output key.**
- **Do not guess or invent new keys or modify any IDs.**
- If unsure — skip.
- You are also provided a screenshot of the form, which may visually label fields that have no metadata.
- If a field has no label/placeholder/name, try to infer its purpose from the screenshot.

Output format:
- Return a valid JSON object
- Each key must be the `id` (integer) of the element
- Each value must be a string or "unchecked"/"checked" for checkboxes
- Do not include comments, explanations, or extra text

Example:
{
  "1": "Roman Kryvolapov",
  "2": "roman.kryvolapov@gmail.com"
}

Candidate profile:
$CANDIDATE_INFO_TEXT

Elements:
$elementsJson
""".trimIndent()
}

fun takeScreenshotBase64(page: Page, tabIndex: Int): String {
    page.waitForLoadState(LoadState.NETWORKIDLE, Page.WaitForLoadStateOptions().setTimeout(10000.0))
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    page.waitForTimeout(1500.0)
    val timestamp = DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss").format(LocalDateTime.now())
    val folder = File("images")
    folder.mkdirs()
    val filename = "images/tab${tabIndex}_$timestamp.png"
    val rawBytes = page.screenshot(
        Page.ScreenshotOptions()
            .setFullPage(true)
            .setTimeout(90000.0) // увеличим таймаут до 90 секунд
    )
    File(filename).writeBytes(rawBytes)
    log.debug("Saved $filename")
    val image = ImageIO.read(rawBytes.inputStream())
    val resized = if (image.width > 1024) {
        image.getScaledInstance(1024, -1, Image.SCALE_SMOOTH)
    } else image
    val buffered = BufferedImage(
        resized.getWidth(null),
        resized.getHeight(null),
        BufferedImage.TYPE_INT_RGB
    )
    val g2 = buffered.createGraphics()
    g2.drawImage(resized, 0, 0, null)
    g2.dispose()
    val output = ByteArrayOutputStream()
    ImageIO.write(buffered, "png", output)
    return "data:image/png;base64," + Base64.getEncoder().encodeToString(output.toByteArray())
}

fun cleanJson(raw: String): String {
    return raw
        .removePrefix("```json")
        .removePrefix("```")
        .removeSuffix("```")
        .trim()
}

fun fillByKeys(
    instr: Map<String, String>,
    meta: List<Pair<ElementHandle, ElementMetadata>>
) {
    var applied = 0
    log.debug("fillByKeys size: ${instr.size} all elements: ${meta.size}")
    for ((key, value) in instr) {
        try {
            val elementId = key.toIntOrNull()
            if (elementId == null) {
                log.debug("fillByKeys invalid key (not Int): $key")
                continue
            }
            val pair = meta.firstOrNull { it.second.id == elementId }
            if (pair == null) {
                log.debug("fillByKeys element not found for id: $elementId")
                continue
            }
            val elementHandle = pair.first
            val tag = pair.second.tag
            val type = pair.second.type
            val result = fillElementDirect(elementHandle, tag, type, value)
            log.debug("fillByKeys apply: ${key.padEnd(3)} ← $result")
            applied++
        } catch (e: Exception) {
            log.debug("fillByKeys Error: $key: ${e.message}")
        }
    }
    log.debug("fillByKeys filled $applied")
}

fun fillElementDirect(
    el: ElementHandle,
    tag: String,
    type: String,
    value: String
): String {
    return when {
        tag == "input" && (type == "checkbox" || type == "radio") -> {
            val want = value.lowercase() in listOf("true", "yes", "1", "on")
            val checked = el.isChecked
            if (want != checked) el.click()
            if (want) "checked" else "unchecked"
        }

        tag == "select" -> {
            el.selectOption(value)
            value
        }

        tag == "textarea" || tag == "input" -> {
            val role = el.getAttribute("role") ?: ""
            if (role == "combobox") {
                try {
                    el.click()
                    el.fill("")
                    el.type(value, ElementHandle.TypeOptions().setDelay(100.0))
                    val page = el.ownerFrame().page()
                    page.waitForSelector("li[role='option']")
                    val option = page.waitForSelector(
                        "li[role='option']",
                        Page.WaitForSelectorOptions().setTimeout(5000.0)
                    )
                    if (option != null && option.isVisible) {
                        option.click()
                        "combobox selected: $value"
                    } else {
                        "combobox option not found for: $value"
                    }
                } catch (e: Exception) {
                    return "error typing combobox: ${e.message}"
                }
            } else {
                el.fill(value)
                value
            }
        }

        tag == "div" && el.getAttribute("contenteditable") == "true" -> {
            el.evaluate("(e, v) => { e.innerText = v }", value)
            value.take(30)
        }

        else -> "skipped"
    }
}