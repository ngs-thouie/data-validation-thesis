use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AiTextRequest {
    api_key: String,
    model: String,
    system: String,
    prompt: String,
    max_tokens: u16,
}

#[derive(Debug, Serialize)]
struct AiTextResponse {
    content: String,
}

#[derive(Debug, Serialize)]
struct DeepSeekRequest<'a> {
    model: &'a str,
    messages: Vec<DeepSeekMessage<'a>>,
    temperature: f32,
    max_tokens: u16,
}

#[derive(Debug, Serialize)]
struct DeepSeekMessage<'a> {
    role: &'a str,
    content: String,
}

#[derive(Debug, Deserialize)]
struct DeepSeekResponse {
    choices: Vec<DeepSeekChoice>,
}

#[derive(Debug, Deserialize)]
struct DeepSeekChoice {
    message: DeepSeekChoiceMessage,
}

#[derive(Debug, Deserialize)]
struct DeepSeekChoiceMessage {
    content: String,
}

#[tauri::command]
async fn request_deepseek_text(request: AiTextRequest) -> Result<AiTextResponse, String> {
    if request.api_key.trim().is_empty() {
        return Err("DeepSeek API key is required".to_string());
    }

    let payload = DeepSeekRequest {
        model: &request.model,
        temperature: 0.3,
        max_tokens: request.max_tokens,
        messages: vec![
            DeepSeekMessage {
                role: "system",
                content: request.system,
            },
            DeepSeekMessage {
                role: "user",
                content: request.prompt,
            },
        ],
    };

    let response = reqwest::Client::new()
        .post("https://api.deepseek.com/chat/completions")
        .bearer_auth(request.api_key.trim())
        .json(&payload)
        .send()
        .await
        .map_err(|error| format!("DeepSeek request failed: {error}"))?;

    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        return Err(format!("DeepSeek API returned {status}: {body}"));
    }

    let body = response
        .json::<DeepSeekResponse>()
        .await
        .map_err(|error| format!("Invalid DeepSeek response: {error}"))?;
    let content = body
        .choices
        .first()
        .map(|choice| choice.message.content.trim().to_string())
        .filter(|content| !content.is_empty())
        .ok_or_else(|| "DeepSeek response did not include content".to_string())?;

    Ok(AiTextResponse { content })
}

pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![request_deepseek_text])
        .run(tauri::generate_context!())
        .expect("error while running Template Desktop App");
}
