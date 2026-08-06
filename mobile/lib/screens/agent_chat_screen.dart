import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../state/providers.dart';

class ChatMessage {
  ChatMessage({
    required this.sender,
    required this.text,
    this.intent,
    this.isError = false,
  });

  final String sender; // 'user' | 'agent'
  final String text;
  final String? intent;
  final bool isError;
}

class AgentChatScreen extends ConsumerStatefulWidget {
  const AgentChatScreen({super.key});

  @override
  ConsumerState<AgentChatScreen> createState() => _AgentChatScreenState();
}

class _AgentChatScreenState extends ConsumerState<AgentChatScreen> {
  final _controller = TextEditingController();
  final _scrollController = ScrollController();
  final List<ChatMessage> _messages = [];
  bool _isLoading = false;

  @override
  void initState() {
    super.initState();
    _messages.add(
      ChatMessage(
        sender: 'agent',
        text: '👋 Welcome to **AI Payment Assistant**!\n\n'
            'Powered by **Gemini 3.5 Flash Lite**, XGBoost Fraud Models, and Payment RAG.\n\n'
            'Ask me anything about:\n'
            '• 🛡️ Transaction Fraud Risk Scoring\n'
            '• 🔒 Merchant Domain & URL Verification\n'
            '• ⚖️ Payment Tech Comparison (Visa vs Apple Pay vs PayPal)\n'
            '• 📖 Payment Specifications & ISO 20022 RAG',
        intent: 'AI_WELCOME',
      ),
    );
  }

  @override
  void dispose() {
    _controller.dispose();
    _scrollController.dispose();
    super.dispose();
  }

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scrollController.hasClients) {
        _scrollController.animateTo(
          _scrollController.position.maxScrollExtent,
          duration: const Duration(milliseconds: 300),
          curve: Curves.easeOut,
        );
      }
    });
  }

  Future<void> _sendMessage(String text) async {
    final prompt = text.trim();
    if (prompt.isEmpty || _isLoading) return;

    _controller.clear();
    setState(() {
      _messages.add(ChatMessage(sender: 'user', text: prompt));
      _isLoading = true;
    });
    _scrollToBottom();

    try {
      final agentService = ref.read(agentServiceProvider);
      final res = await agentService.chat(prompt);

      final intent = res['intent'] as String? ?? 'AI_ASSISTANT';
      final responseData = res['response'];

      String answerText = 'No response generated.';
      if (responseData is Map) {
        if (responseData.containsKey('answer')) {
          answerText = responseData['answer'].toString();
        } else if (responseData.containsKey('report')) {
          answerText = responseData['report'].toString();
        } else if (responseData.containsKey('llm_response')) {
          final pred = responseData['prediction'] == 1 ? '⚠️ HIGH FRAUD RISK' : '✅ LEGITIMATE TRANSACTION';
          final prob = responseData['fraud_probability'] != null
              ? '${((responseData['fraud_probability'] as num) * 100).toStringAsFixed(1)}%'
              : 'N/A';
          answerText = '### Risk Assessment Outcome\n'
              '**Status:** $pred\n'
              '**Fraud Probability Score:** $prob\n\n'
              '${responseData['llm_response']}';
        }
      } else if (responseData != null) {
        answerText = responseData.toString();
      }

      if (mounted) {
        setState(() {
          _messages.add(ChatMessage(sender: 'agent', text: answerText, intent: intent));
          _isLoading = false;
        });
        _scrollToBottom();
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _messages.add(
            ChatMessage(
              sender: 'agent',
              text: '❌ Could not reach AI Agent: $e',
              isError: true,
            ),
          );
          _isLoading = false;
        });
        _scrollToBottom();
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF0F172A),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0F172A),
        elevation: 0,
        iconTheme: const IconThemeData(color: Colors.white),
        title: Row(
          children: [
            Container(
              padding: const EdgeInsets.all(8),
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                gradient: const LinearGradient(colors: [Color(0xFF3B82F6), Color(0xFF8B5CF6)]),
                boxShadow: [
                  BoxShadow(
                    color: const Color(0xFF3B82F6).withOpacity(0.4),
                    blurRadius: 10,
                  ),
                ],
              ),
              child: const Icon(Icons.psychology, color: Colors.white, size: 20),
            ),
            const SizedBox(width: 10),
            const Column(
              crossAxisAlignment: CrossAxisAlignment.start,

              children: [
                Text('AI Payment Agent', style: TextStyle(color: Colors.white, fontSize: 16, fontWeight: FontWeight.bold)),
                Text('Gemini 3.5 Flash Lite • Active', style: TextStyle(color: Color(0xFF34D399), fontSize: 11)),
              ],
            ),
          ],
        ),
      ),
      body: Column(
        children: [
          // Preset Prompt Chips
          SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
            child: Row(
              children: [
                _GlassChip(
                  label: '💳 Visa vs Apple Pay vs PayPal',
                  onTap: () => _sendMessage('Compare Visa vs Apple Pay vs PayPal'),
                ),
                _GlassChip(
                  label: '🔒 Is stripe.com safe?',
                  onTap: () => _sendMessage('Is https://stripe.com safe for payments?'),
                ),
                _GlassChip(
                  label: '📖 What is EMV QR Code?',
                  onTap: () => _sendMessage('What are EMV QR Code Specifications?'),
                ),
                _GlassChip(
                  label: '🛡️ Check fraud score',
                  onTap: () => _sendMessage('Evaluate transaction fraud risk for a transfer of 150000'),
                ),
              ],
            ),
          ),
          const Divider(color: Colors.white12, height: 1),

          // Message List
          Expanded(
            child: ListView.builder(
              controller: _scrollController,
              padding: const EdgeInsets.all(14),
              itemCount: _messages.length,
              itemBuilder: (context, index) {
                final msg = _messages[index];
                final isUser = msg.sender == 'user';

                return Align(
                  alignment: isUser ? Alignment.centerRight : Alignment.centerLeft,
                  child: Container(
                    margin: const EdgeInsets.symmetric(vertical: 6),
                    constraints: BoxConstraints(
                      maxWidth: MediaQuery.of(context).size.width * 0.85,
                    ),
                    padding: const EdgeInsets.all(14),
                    decoration: BoxDecoration(
                      color: isUser
                          ? const Color(0xFF2563EB)
                          : msg.isError
                              ? const Color(0xFF7F1D1D)
                              : const Color(0xFF1E293B),
                      borderRadius: BorderRadius.only(
                        topLeft: const Radius.circular(18),
                        topRight: const Radius.circular(18),
                        bottomLeft: Radius.circular(isUser ? 18 : 4),
                        bottomRight: Radius.circular(isUser ? 4 : 18),
                      ),
                      border: Border.all(
                        color: isUser ? const Color(0xFF60A5FA).withOpacity(0.3) : Colors.white.withOpacity(0.08),
                      ),
                      boxShadow: [
                        BoxShadow(
                          color: Colors.black.withOpacity(0.2),
                          blurRadius: 8,
                          offset: const Offset(0, 4),
                        ),
                      ],
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        if (msg.intent != null) ...[
                          Container(
                            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                            decoration: BoxDecoration(
                              color: const Color(0xFF3B82F6).withOpacity(0.25),
                              borderRadius: BorderRadius.circular(6),
                              border: Border.all(color: const Color(0xFF60A5FA).withOpacity(0.3)),
                            ),
                            child: Text(
                              'INTENT: ${msg.intent!}',
                              style: const TextStyle(
                                color: Color(0xFF93C5FD),
                                fontSize: 10,
                                fontWeight: FontWeight.bold,
                                letterSpacing: 0.5,
                              ),
                            ),
                          ),
                          const SizedBox(height: 8),
                        ],
                        SelectableText(
                          msg.text,
                          style: const TextStyle(color: Colors.white, fontSize: 14, height: 1.45),
                        ),
                      ],
                    ),
                  ),
                );
              },
            ),
          ),

          if (_isLoading)
            Container(
              padding: const EdgeInsets.symmetric(vertical: 10, horizontal: 16),
              margin: const EdgeInsets.only(bottom: 8),
              decoration: BoxDecoration(
                color: const Color(0xFF1E293B),
                borderRadius: BorderRadius.circular(16),
              ),
              child: const Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  SizedBox(width: 14, height: 14, child: CircularProgressIndicator(color: Color(0xFF60A5FA), strokeWidth: 2)),
                  SizedBox(width: 10),
                  Text('AI Agent is analyzing & synthesizing...', style: TextStyle(color: Color(0xFF94A3B8), fontSize: 12)),
                ],
              ),
            ),

          // Bottom Input Dock
          Container(
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: const Color(0xFF1E293B),
              border: Border(top: BorderSide(color: Colors.white.withOpacity(0.1))),
            ),
            child: SafeArea(
              child: Row(
                children: [
                  Expanded(
                    child: TextField(
                      controller: _controller,
                      style: const TextStyle(color: Colors.white),
                      textInputAction: TextInputAction.send,
                      onSubmitted: _sendMessage,
                      decoration: InputDecoration(
                        hintText: 'Ask AI Agent about payments, domain security, fraud...',
                        hintStyle: const TextStyle(color: Color(0xFF64748B), fontSize: 13),
                        filled: true,
                        fillColor: const Color(0xFF0F172A),
                        contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                        enabledBorder: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(16),
                          borderSide: BorderSide(color: Colors.white.withOpacity(0.1)),
                        ),
                        focusedBorder: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(16),
                          borderSide: const BorderSide(color: Color(0xFF3B82F6), width: 1.5),
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 10),
                  Container(
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      gradient: const LinearGradient(colors: [Color(0xFF2563EB), Color(0xFF7C3AED)]),
                      boxShadow: [
                        BoxShadow(
                          color: const Color(0xFF2563EB).withOpacity(0.4),
                          blurRadius: 10,
                        ),
                      ],
                    ),
                    child: IconButton(
                      icon: const Icon(Icons.send_rounded, color: Colors.white, size: 20),
                      onPressed: _isLoading ? null : () => _sendMessage(_controller.text),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _GlassChip extends StatelessWidget {
  const _GlassChip({required this.label, required this.onTap});

  final String label;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(right: 8),
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(12),
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
          decoration: BoxDecoration(
            color: const Color(0xFF1E293B),
            borderRadius: BorderRadius.circular(12),
            border: Border.all(color: const Color(0xFF3B82F6).withOpacity(0.3)),
          ),
          child: Text(
            label,
            style: const TextStyle(color: Color(0xFF93C5FD), fontSize: 12, fontWeight: FontWeight.w500),
          ),
        ),
      ),
    );
  }
}
