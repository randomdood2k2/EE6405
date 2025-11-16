/**
 * ============================================
 * SARCASM DETECTION DASHBOARD - MAIN SCRIPT
 * ============================================
 * A multi-model sarcasm detection system with
 * explainable AI visualization.
 */

// ============================================
// Type Definitions
// ============================================

/**
 * Represents a single token with its influence value
 * in the explainable AI heatmap.
 */
interface ExplanationToken {
  token: string;
  value: number; // Range: -1.0 (strong non-sarcasm) to 1.0 (strong sarcasm)
}

/**
 * Example input data for each model.
 */
interface Example {
  [key: string]: string;
}

/**
 * Configuration for each available model.
 */
interface ModelConfig {
  name: string;           // Display name of the model
  about: string;          // Description of what the model does
  formId: string;         // ID of the form to show
  inputs: string[];       // IDs of input textareas
  example: Example;       // Example data to populate
}

/**
 * Response structure from the API (mocked).
 */
interface ApiResponse {
  verdict: "Sarcasm" | "Not Sarcasm";
  confidence_score: number;   // Range: 0.0 to 1.0
  model_used: string;
  explanation: ExplanationToken[];
  error?: string | null;
}

/**
 * Collection of all model configurations.
 */
interface ModelConfigMap {
  [key: string]: ModelConfig;
}

// ============================================
// State Management - Model Configurations
// ============================================

const MODEL_CONFIG: ModelConfigMap = {
  reddit: {
    name: "Reddit Comment Analyzer",
    about: "This model analyzes sarcasm in Reddit comment threads by examining the context of both parent and reply comments. It's trained on the SARC dataset.",
    formId: "reddit-form",
    inputs: ["parent-comment", "reply-comment"],
    example: {
      "parent-comment": "I just love when my code works perfectly on the first try!",
      "reply-comment": "Yeah, that happens to me all the time. Every single day."
    }
  },
  headline: {
    name: "News Headline Analyzer",
    about: "Specialized in detecting sarcasm in news headlines. This model understands the subtle irony often present in satirical news sources.",
    formId: "headline-form",
    inputs: ["headline-text"],
    example: {
      "headline-text": "Local Man's Internet Argument Continues Into 47th Hour, Victory Within Reach"
    }
  },
  twitter: {
    name: "Tweet Analyzer",
    about: "Optimized for short-form social media content. This model detects sarcasm in tweets by analyzing linguistic patterns, hashtags, and context.",
    formId: "twitter-form",
    inputs: ["tweet-text"],
    example: {
      "tweet-text": "Oh great, another software update. I was just getting comfortable with the last one."
    }
  }
};

// ============================================
// DOM Element Selection
// ============================================

const modelSelector = document.getElementById('model-selector') as HTMLSelectElement;
const modelAbout = document.getElementById('model-about') as HTMLDivElement;
const analyzeBtn = document.getElementById('analyze-btn') as HTMLButtonElement;
const exampleBtn = document.getElementById('example-btn') as HTMLButtonElement;
const resultsSection = document.getElementById('results-section') as HTMLElement;
const loader = document.getElementById('loader') as HTMLDivElement;
const errorDisplay = document.getElementById('error-display') as HTMLDivElement;
const errorMessage = document.getElementById('error-message') as HTMLParagraphElement;
const resultsContent = document.getElementById('results-content') as HTMLDivElement;
const verdictCard = document.getElementById('verdict-card') as HTMLDivElement;
const verdictIcon = document.getElementById('verdict-icon') as HTMLDivElement;
const verdictText = document.getElementById('verdict-text') as HTMLDivElement;
const confidenceFill = document.getElementById('confidence-fill') as HTMLDivElement;
const confidenceValue = document.getElementById('confidence-value') as HTMLSpanElement;
const modelUsed = document.getElementById('model-used') as HTMLSpanElement;
const xaiHeatmap = document.getElementById('xai-heatmap') as HTMLDivElement;

// ============================================
// Initialization
// ============================================

/**
 * Initialize the application on DOM load.
 */
function init(): void {
  // Populate model selector dropdown
  populateModelSelector();
  
  // Attach event listeners
  modelSelector.addEventListener('change', handleModelChange);
  analyzeBtn.addEventListener('click', handleAnalysis);
  exampleBtn.addEventListener('click', loadExample);
  
  // Trigger initial model change to show default form
  modelSelector.dispatchEvent(new Event('change'));
}

/**
 * Populate the model selector dropdown with available models.
 */
function populateModelSelector(): void {
  modelSelector.innerHTML = '';
  
  Object.keys(MODEL_CONFIG).forEach(key => {
    const option = document.createElement('option');
    option.value = key;
    option.textContent = MODEL_CONFIG[key].name;
    modelSelector.appendChild(option);
  });
}

// ============================================
// Event Handlers
// ============================================

/**
 * Handle model selection change.
 * Shows the appropriate input form and updates model information.
 */
function handleModelChange(): void {
  const modelKey = modelSelector.value;
  const config = MODEL_CONFIG[modelKey];
  
  if (!config) {
    console.error(`Model configuration not found for key: ${modelKey}`);
    return;
  }
  
  // Hide all input forms
  const allForms = document.querySelectorAll('.input-form');
  allForms.forEach(form => {
    (form as HTMLElement).style.display = 'none';
  });
  
  // Show the selected model's form
  const targetForm = document.getElementById(config.formId);
  if (targetForm) {
    targetForm.style.display = 'block';
  }
  
  // Update model about section
  modelAbout.textContent = config.about;
  
  // Clear any previous results
  resultsSection.style.display = 'none';
  resultsContent.style.display = 'none';
}

/**
 * Load example data into the currently visible form.
 */
function loadExample(): void {
  const modelKey = modelSelector.value;
  const config = MODEL_CONFIG[modelKey];
  
  if (!config) return;
  
  // Populate input fields with example data
  config.inputs.forEach(inputId => {
    const inputElement = document.getElementById(inputId) as HTMLTextAreaElement;
    if (inputElement && config.example[inputId]) {
      inputElement.value = config.example[inputId];
      
      // Add a subtle animation
      inputElement.style.transition = 'background-color 0.3s ease';
      inputElement.style.backgroundColor = 'rgba(99, 102, 241, 0.2)';
      setTimeout(() => {
        inputElement.style.backgroundColor = '';
      }, 500);
    }
  });
}

/**
 * Handle the analysis button click.
 * Validates input, calls the API, and displays results.
 */
async function handleAnalysis(): Promise<void> {
  const modelKey = modelSelector.value;
  const config = MODEL_CONFIG[modelKey];
  
  if (!config) return;
  
  // Gather input values
  const inputs: { [key: string]: string } = {};
  let hasEmptyInput = false;
  
  config.inputs.forEach(inputId => {
    const inputElement = document.getElementById(inputId) as HTMLTextAreaElement;
    if (inputElement) {
      inputs[inputId] = inputElement.value.trim();
      if (!inputs[inputId]) {
        hasEmptyInput = true;
      }
    }
  });
  
  // Validate inputs
  if (hasEmptyInput) {
    showError('Please fill in all required fields before analyzing.');
    return;
  }
  
  // Show loading state
  resultsSection.style.display = 'block';
  loader.style.display = 'block';
  errorDisplay.style.display = 'none';
  resultsContent.style.display = 'none';
  
  try {
    // Simulate API call
    const response = await fetchMockApi(modelKey, inputs);
    
    // Hide loader
    loader.style.display = 'none';
    
    // Check for API errors
    if (response.error) {
      showError(response.error);
      return;
    }
    
    // Display results
    renderResults(response);
    renderHeatmap(response.explanation);
    
    // Show results content
    resultsContent.style.display = 'block';
    
  } catch (error) {
    loader.style.display = 'none';
    showError('An unexpected error occurred. Please try again.');
    console.error('Analysis error:', error);
  }
}

// ============================================
// API Configuration
// ============================================

/**
 * Backend API base URL.
 * Change this for production deployment.
 */
const API_BASE_URL = 'http://localhost:5001';

// ============================================
// API Integration
// ============================================

/**
 * Call the real backend API for sarcasm detection.
 * Falls back to mock API for models that aren't implemented yet.
 * 
 * @param modelKey - The selected model key
 * @param inputs - The input text data
 * @returns Promise resolving to ApiResponse
 */
async function fetchMockApi(modelKey: string, inputs: { [key: string]: string }): Promise<ApiResponse> {
  // For Reddit, Headline, and Twitter models, use real API
  if (modelKey === 'reddit' || modelKey === 'headline' || modelKey === 'twitter') {
    return await fetchRealApi(modelKey, inputs);
  }
  
  // For other models, use mock responses (to be implemented)
  return await fetchMockApiLegacy(modelKey);
}

/**
 * Call the real backend API.
 * 
 * @param modelKey - The selected model key
 * @param inputs - The input text data
 * @returns Promise resolving to ApiResponse
 */
async function fetchRealApi(modelKey: string, inputs: { [key: string]: string }): Promise<ApiResponse> {
  try {
    const response = await fetch(`${API_BASE_URL}/api/analyze/${modelKey}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(inputs)
    });
    
    if (!response.ok) {
      const errorData = await response.json();
      return {
        verdict: "Not Sarcasm",
        confidence_score: 0,
        model_used: "Error",
        explanation: [],
        error: errorData.error || `HTTP error ${response.status}`
      };
    }
    
    const data = await response.json();
    return data;
    
  } catch (error) {
    console.error('API call failed:', error);
    return {
      verdict: "Not Sarcasm",
      confidence_score: 0,
      model_used: "Error",
      explanation: [],
      error: `Failed to connect to backend server. Make sure it's running at ${API_BASE_URL}`
    };
  }
}

/**
 * Mock API for models not yet implemented.
 * 
 * @param modelKey - The selected model key
 * @param inputs - The input text data
 * @returns Promise resolving to ApiResponse
 */
async function fetchMockApiLegacy(modelKey: string): Promise<ApiResponse> {
  // Simulate network delay
  await new Promise(resolve => setTimeout(resolve, 1500));
  
  // Generate mock responses based on model type
  const mockResponses: { [key: string]: ApiResponse } = {
    reddit: {
      verdict: "Sarcasm",
      confidence_score: 0.87,
      model_used: "Reddit SARC-BERT v2.1",
      explanation: [
        { token: "Yeah,", value: 0.3 },
        { token: "that", value: 0.1 },
        { token: "happens", value: 0.5 },
        { token: "to", value: 0.0 },
        { token: "me", value: 0.1 },
        { token: "all", value: 0.8 },
        { token: "the", value: 0.7 },
        { token: "time.", value: 0.9 },
        { token: "Every", value: 0.85 },
        { token: "single", value: 0.75 },
        { token: "day.", value: 0.95 }
      ]
    },
    headline: {
      verdict: "Sarcasm",
      confidence_score: 0.92,
      model_used: "Headline Irony Detector v1.5 (Mock)",
      explanation: [
        { token: "Local", value: 0.2 },
        { token: "Man's", value: 0.1 },
        { token: "Internet", value: 0.4 },
        { token: "Argument", value: 0.6 },
        { token: "Continues", value: 0.5 },
        { token: "Into", value: 0.3 },
        { token: "47th", value: 0.9 },
        { token: "Hour,", value: 0.85 },
        { token: "Victory", value: 0.7 },
        { token: "Within", value: 0.6 },
        { token: "Reach", value: 0.8 }
      ]
    },
    twitter: {
      verdict: "Sarcasm",
      confidence_score: 0.81,
      model_used: "Twitter Sentiment XL (Mock)",
      explanation: [
        { token: "Oh", value: 0.6 },
        { token: "great,", value: 0.9 },
        { token: "another", value: 0.7 },
        { token: "software", value: 0.3 },
        { token: "update.", value: 0.5 },
        { token: "I", value: 0.1 },
        { token: "was", value: 0.2 },
        { token: "just", value: 0.4 },
        { token: "getting", value: 0.3 },
        { token: "comfortable", value: 0.6 },
        { token: "with", value: 0.1 },
        { token: "the", value: 0.1 },
        { token: "last", value: 0.4 },
        { token: "one", value: 0.2 },
        { token: "🙄", value: 0.95 }
      ]
    }
  };
  
  // Return the mock response for the selected model
  return mockResponses[modelKey] || mockResponses.reddit;
}

// ============================================
// Rendering Functions
// ============================================

/**
 * Render the analysis results (verdict, confidence score, etc.)
 * 
 * @param data - The API response data
 */
function renderResults(data: ApiResponse): void {
  // Update verdict
  const isSarcasm = data.verdict === "Sarcasm";
  
  verdictCard.className = 'verdict-card ' + (isSarcasm ? 'sarcasm' : 'not-sarcasm');
  
  // Set verdict icon with SVG
  if (isSarcasm) {
    verdictIcon.innerHTML = `
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width: 40px; height: 40px;">
        <path d="M8 14s1.5 2 4 2 4-2 4-2"></path>
        <line x1="9" y1="9" x2="9.01" y2="9"></line>
        <line x1="15" y1="9" x2="15.01" y2="9"></line>
        <circle cx="12" cy="12" r="10"></circle>
      </svg>
    `;
  } else {
    verdictIcon.innerHTML = `
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width: 40px; height: 40px;">
        <circle cx="12" cy="12" r="10"></circle>
        <path d="M8 14s1.5 2 4 2 4-2 4-2"></path>
        <line x1="9" y1="9" x2="9.01" y2="9"></line>
        <line x1="15" y1="9" x2="15.01" y2="9"></line>
      </svg>
    `;
  }
  
  verdictText.textContent = data.verdict;
  
  // Update confidence score
  const confidencePercent = Math.round(data.confidence_score * 100);
  confidenceFill.style.width = `${confidencePercent}%`;
  confidenceValue.textContent = `${confidencePercent}%`;
  
  // Update model info
  modelUsed.textContent = data.model_used;
}

/**
 * Render the XAI heatmap showing word-level influence.
 * 
 * @param explanation - Array of tokens with influence values
 */
function renderHeatmap(explanation: ExplanationToken[]): void {
  // Clear existing content
  xaiHeatmap.innerHTML = '';
  
  // Create a span for each token
  explanation.forEach(token => {
    const influence = Number(token.value);
    const normalizedInfluence = Number.isFinite(influence) ? influence : 0;
    const influenceLabel = normalizedInfluence.toFixed(3);
    const tooltipText = `Influence: ${influenceLabel}`;
    
    const span = document.createElement('span');
    span.textContent = token.token;
    span.title = tooltipText;
    span.setAttribute('data-tooltip', tooltipText);
    span.setAttribute('data-influence', influenceLabel);
    span.setAttribute('aria-label', tooltipText);
    span.tabIndex = 0;
    
    // Apply color based on influence value
    const color = mapValueToColor(normalizedInfluence);
    span.style.backgroundColor = color;
    
    // Adjust text color for readability
    const absValue = Math.abs(normalizedInfluence);
    if (absValue > 0.5) {
      span.style.color = '#ffffff';
      span.style.fontWeight = '600';
    } else {
      span.style.color = 'var(--text-primary)';
    }
    
    xaiHeatmap.appendChild(span);
  });
}

/**
 * Map an influence value to an HSLA color.
 * 
 * Positive values (sarcasm indicators) -> Red
 * Negative values (non-sarcasm indicators) -> Blue
 * Zero (neutral) -> Transparent
 * 
 * @param value - Influence value between -1.0 and 1.0
 * @returns HSLA color string
 */
function mapValueToColor(value: number): string {
  // Clamp value to [-1, 1] range
  const clampedValue = Math.max(-1, Math.min(1, value));
  
  if (clampedValue > 0) {
    // Positive values: Red (hue 0)
    // Map 0.0 -> transparent, 1.0 -> fully opaque red
    const alpha = Math.abs(clampedValue) * 0.7; // Max alpha of 0.7 for better readability
    return `hsla(0, 80%, 50%, ${alpha})`;
  } else if (clampedValue < 0) {
    // Negative values: Blue (hue 210)
    // Map 0.0 -> transparent, -1.0 -> fully opaque blue
    const alpha = Math.abs(clampedValue) * 0.7;
    return `hsla(210, 80%, 50%, ${alpha})`;
  } else {
    // Neutral: Transparent
    return 'transparent';
  }
}

/**
 * Display an error message to the user.
 * 
 * @param message - The error message to display
 */
function showError(message: string): void {
  errorMessage.textContent = message;
  errorDisplay.style.display = 'block';
  resultsContent.style.display = 'none';
}

// ============================================
// Application Entry Point
// ============================================

// Initialize the application when DOM is fully loaded
document.addEventListener('DOMContentLoaded', init);

