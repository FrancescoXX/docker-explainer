use axum::{extract::State, routing::post, Json, Router};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::generation::LogitsProcessor;
use candle_transformers::models::llama::{Cache, Llama, LlamaConfig};
use hf_hub::{api::sync::ApiBuilder, Repo};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::sync::Mutex;
use tokenizers::Tokenizer;
use tower_http::services::ServeDir;

#[derive(Deserialize)]
struct AnalysisRequest {
    dockerfile_content: String,
}

#[derive(Serialize)]
struct AnalysisResponse {
    analysis: String,
}

struct AppState {
    model: Llama,
    tokenizer: Tokenizer,
    device: Device,
    config: candle_transformers::models::llama::Config,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Detect NVIDIA GPU on DigitalOcean
    let device = Device::new_cuda(0).expect("CUDA not found! Ensure drivers are installed.");
    
    // Using TinyLlama-1.1B for fast, token-free inference
    let api = ApiBuilder::new().build()?;
    let repo = api.repo(Repo::model("TinyLlama/TinyLlama-1.1B-Chat-v1.0".to_string()));
    
    println!("Loading model weights into GPU VRAM...");
    let tokenizer_path = repo.get("tokenizer.json")?;
    let config_path = repo.get("config.json")?;
    let weights_path = repo.get("model.safetensors")?;

    let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(anyhow::Error::msg)?;
    let llama_config: LlamaConfig = serde_json::from_reader(std::fs::File::open(config_path)?)?;
    let config = llama_config.into_config(false);

    let dtype = DType::F16;
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[weights_path], dtype, &device)?
    };
    let model = Llama::load(vb, &config)?;

    let state = Arc::new(Mutex::new(AppState { model, tokenizer, device, config }));

    let app = Router::new()
        .route("/analyze", post(analyze_handler))
        .fallback_service(ServeDir::new("./static"))
        .with_state(state);

    println!("🚀 AI Microservice LIVE at http://0.0.0.0:8080");
    let listener = tokio::net::TcpListener::bind("0.0.0.0:8080").await?;
    axum::serve(listener, app).await?;

    Ok(())
}

async fn analyze_handler(
    State(state): State<Arc<Mutex<AppState>>>,
    Json(payload): Json<AnalysisRequest>,
) -> Json<AnalysisResponse> {
    let mut s = state.lock().await;
    
    let prompt = format!("<|system|>\nYou are a DevOps expert. Analyze this Dockerfile and suggest improvements.\n<|user|>\n{}\n<|assistant|>\n", 
    payload.dockerfile_content);

    let tokens = s.tokenizer.encode(prompt, true).unwrap();
    let prompt_len = tokens.get_ids().len();
    let mut tokens_ids = tokens.get_ids().to_vec();
    let mut logits_processor = LogitsProcessor::new(42, Some(0.7), None);
    let mut cache = Cache::new(true, DType::F16, &s.config, &s.device).unwrap();

    for i in 0..400 {
        let context_size = if i > 0 { 1 } else { tokens_ids.len() };
        let start_pos = tokens_ids.len().saturating_sub(context_size);
        let input = Tensor::new(&tokens_ids[start_pos..], &s.device).unwrap().unsqueeze(0).unwrap();
        
        let logits = s.model.forward(&input, start_pos, &mut cache).unwrap();
        let logits = logits.get(0).unwrap();
        let next_token = logits_processor.sample(&logits).unwrap();
        
        tokens_ids.push(next_token);
        
        if next_token == 2 { break; } 
    }

    let generated_text = s.tokenizer.decode(&tokens_ids[prompt_len..], true).unwrap();

    Json(AnalysisResponse { analysis: generated_text })
}