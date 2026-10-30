// Example: How to integrate Context Cost Verifier in Flutter (SynCare / ai_assistant_page.dart)
//
// Add 'http: ^1.2.0' to your SynCare pubspec.yaml if not already present.

import 'dart:convert';
import 'package:http/http.dart' as http;

class PromptCostReport {
  final String model;
  final int totalPromptTokens;
  final double costPerRequestUsd;
  final double monthlyCost50kUsd;
  final double prefillMs;
  final Map<String, int> segmentTokens;
  final List<String> insights;

  PromptCostReport({
    required this.model,
    required this.totalPromptTokens,
    required this.costPerRequestUsd,
    required this.monthlyCost50kUsd,
    required this.prefillMs,
    required this.segmentTokens,
    required this.insights,
  });

  factory PromptCostReport.fromJson(Map<String, dynamic> json) {
    final tokensRaw = (json['tokens_by_segment'] as Map<String, dynamic>?) ?? {};
    final segmentMap = tokensRaw.map((k, v) => MapEntry(k, (v as num).toInt()));

    return PromptCostReport(
      model: json['model'] ?? '',
      totalPromptTokens: json['total_prompt_tokens'] ?? 0,
      costPerRequestUsd: (json['total_cost_per_request_usd'] as num?)?.toDouble() ?? 0.0,
      monthlyCost50kUsd: (json['monthly_projections_usd']?['50k'] as num?)?.toDouble() ?? 0.0,
      prefillMs: (json['estimated_prefill_ms'] as num?)?.toDouble() ?? 0.0,
      segmentTokens: segmentMap,
      insights: List<String>.from(json['savings_insights'] ?? []),
    );
  }
}

class ContextCostClient {
  final String serverUrl;

  ContextCostClient({this.serverUrl = 'http://localhost:8000'});

  /// Calculates the cost, latency, and token attribution of a prompt before sending to LLM.
  Future<PromptCostReport> verifyPromptCost({
    required String systemPrompt,
    required String patientContext,
    required String userQuery,
    String model = 'gpt-4o-mini',
    int expectedOutputTokens = 150,
  }) async {
    final url = Uri.parse('$serverUrl/v1/verify-cost');
    final response = await http.post(
      url,
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'model': model,
        'system': systemPrompt,
        'retrieved': patientContext,
        'query': userQuery,
        'expected_output_tokens': expectedOutputTokens,
        'monthly_requests': 50000,
      }),
    );

    if (response.statusCode == 200) {
      final data = jsonDecode(response.body);
      return PromptCostReport.fromJson(data);
    } else {
      throw Exception('Failed to verify prompt cost: ${response.statusCode} - ${response.body}');
    }
  }
}

// Example usage inside a Flutter widget / state:
void main() async {
  final client = ContextCostClient();

  print('Verifying prompt cost for SynCare AI Assistant...');
  try {
    final report = await client.verifyPromptCost(
      systemPrompt: 'You are SynCare AI healthcare assistant.',
      patientContext: 'Patient EHR: BP 145/95 mmHg, Glucose 126 mg/dL, Lisinopril 10mg.',
      userQuery: 'What dosage adjustment is recommended for this patient?',
      model: 'gpt-4o-mini',
    );

    print('✓ Total Tokens: ${report.totalPromptTokens}');
    print('✓ Cost per request: \$${report.costPerRequestUsd}');
    print('✓ Monthly Cost (50k): \$${report.monthlyCost50kUsd}');
    print('✓ Segments: ${report.segmentTokens}');
    print('✓ Optimization Advice: ${report.insights.first}');
  } catch (e) {
    print('Error: $e');
  }
}
