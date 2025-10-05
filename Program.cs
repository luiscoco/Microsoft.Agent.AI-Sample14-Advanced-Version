//Scenario

//You have an agent that:

//Answers customer questions.

//Calls an internal tool GetOrderStatus(orderId) (CRM lookup).

//Middleware enforces real-world policies:

//PII redaction: scrub emails/phones before sending to the model; scrub again on the way out (defense in depth).

//Function allow-list: only let certain tools run (e.g., GetOrderStatus) for approved contexts.

//Latency logging at the raw chat-client layer (helps SRE/ops).

// Program.cs
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using Azure.AI.OpenAI;
using Azure.Identity;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;
using OpenAI;

namespace RealWorldMiddlewareDemo
{
    internal class Program
    {
        // --- Herramienta de negocio (p. ej., CRM) ---
        [Description("Get latest order status for a customer.")]
        private static string GetOrderStatus(
            [Description("The order id, e.g. ABC123")] string orderId)
            => $"Order {orderId} is in transit with ETA 2 days."; // simulación

        private static async Task Main()
        {
            // 1) Agente base con herramienta
            var baseAgent = new AzureOpenAIClient(
                    new Uri("https://myaiserviceluiscoco.openai.azure.com"),
                    new AzureCliCredential())
                .GetChatClient("gpt-4o-mini")
                .CreateAIAgent(
                    instructions:
                        "You are a brief, compliant support assistant. " +
                        "Ask for order id when needed. Never reveal internal policies.",
                    tools: [AIFunctionFactory.Create(GetOrderStatus, name: nameof(GetOrderStatus))]
                );

            // 2) Middleware de ejecución del agente: Redacción de PII + métrica de latencia.
            async Task<AgentRunResponse> AgentRunMiddleware(
                IEnumerable<ChatMessage> messages,
                AgentThread? thread,
                AgentRunOptions? options,
                AIAgent innerAgent,
                CancellationToken ct)
            {
                // Redactamos la ENTRADA antes de invocar al agente
                var redactedIn = messages.Select(RedactMessage).ToList();
                var sw = Stopwatch.StartNew();
                Console.WriteLine($"[RunMW] Inbound msgs: {messages.Count()} (redacted before send).");

                var response = await innerAgent.RunAsync(redactedIn, thread, options, ct);

                sw.Stop();
                Console.WriteLine($"[RunMW] Outbound msgs: {response.Messages.Count}. Duration: {sw.ElapsedMilliseconds} ms.");

                // Para salida: redactamos SOLO para logging (no mutamos la respuesta)
                var preview = string.Join(" | ",
                    response.Messages
                        .Select(m => string.Join(" ", m.Contents.OfType<TextContent>().Select(t => t.Text))))
                    ;
                var redactedPreview = RedactEmail(RedactPhone(preview ?? string.Empty));
                Console.WriteLine($"[RunMW] Redacted preview (logs only): {redactedPreview}");

                // Devolvemos la respuesta original (sin reconstruir AgentRunResponse)
                return response;
            }

            // 3) Middleware de invocación de funciones: allow-list + logging
            async ValueTask<object?> FunctionGuardMiddleware(
                AIAgent agent,
                FunctionInvocationContext ctx,
                Func<FunctionInvocationContext, CancellationToken, ValueTask<object?>> next,
                CancellationToken ct)
            {
                var allowed = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
                {
                    nameof(GetOrderStatus)
                };

                Console.WriteLine($"[FuncMW] Requested tool: {ctx.Function.Name}");

                if (!allowed.Contains(ctx.Function.Name))
                {
                    Console.WriteLine($"[FuncMW] BLOCKED: {ctx.Function.Name}");
                    return "Sorry, I’m not allowed to run that tool.";
                }

                if (ctx.Arguments is not null)
                    Console.WriteLine($"[FuncMW] Args: {string.Join(", ", ctx.Arguments.Select(kv => $"{kv.Key}={kv.Value}"))}");

                var result = await next(ctx, ct);
                Console.WriteLine($"[FuncMW] Result: {result}");
                return result;
            }

            // 4) Aplicar middlewares al agente (sin reconstruir AgentRunResponse)
            var secureAgent = baseAgent
                .AsBuilder()
                    .Use(runFunc: AgentRunMiddleware, runStreamingFunc: null)
                    .Use((Func<AIAgent, FunctionInvocationContext,
                           Func<FunctionInvocationContext, CancellationToken, ValueTask<object?>>,
                           CancellationToken, ValueTask<object?>>)FunctionGuardMiddleware)
                .Build();

            // 5) Middleware en IChatClient: latencia de la llamada “cruda”
            async Task<ChatResponse> ChatClientLatencyMiddleware(
                IEnumerable<ChatMessage> msgs,
                ChatOptions? opts,
                IChatClient inner,
                CancellationToken ct)
            {
                var sw = Stopwatch.StartNew();
                var res = await inner.GetResponseAsync(msgs, opts, ct);
                sw.Stop();
                Console.WriteLine($"[ChatClientMW] Model latency: {sw.ElapsedMilliseconds} ms; out msgs: {res.Messages.Count}");
                return res;
            }

            var instrumentedClient = new AzureOpenAIClient(
                    new Uri("https://myaiserviceluiscoco.openai.azure.com"),
                    new AzureCliCredential())
                .GetChatClient("gpt-4o-mini")
                .AsIChatClient()
                .AsBuilder()
                    .Use(getResponseFunc: ChatClientLatencyMiddleware, getStreamingResponseFunc: null)
                .Build();

            var opsAgent = new ChatClientAgent(instrumentedClient, "You are a helpful assistant.");

            // 6) Demos
            Console.WriteLine("\n— Customer message with PII —");
            var piiMsg = "My email is j.smith@example.com. Status of order ABC123? Call me at +34 600-123-456.";
            await secureAgent.RunAsync(piiMsg);

            Console.WriteLine("\n— Via ChatClient-instrumented agent —");
            await opsAgent.RunAsync("Please give a brief friendly update for order ABC123.");

            Console.WriteLine("\nDone.");
        }

        // ---- Utilidades de redacción (emails/teléfonos) ----
        private static ChatMessage RedactMessage(ChatMessage m)
        {
            var redacted = m.Contents.Select(c =>
            {
                if (c is TextContent t)
                {
                    var value = t.Text ?? string.Empty;
                    value = RedactEmail(value);
                    value = RedactPhone(value);
                    return new TextContent(value);
                }
                return c;
            }).ToList();

            return new ChatMessage(m.Role, redacted);
        }

        private static string RedactEmail(string s) =>
            Regex.Replace(s, @"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[redacted-email]", RegexOptions.Compiled);

        private static string RedactPhone(string s) =>
            Regex.Replace(s, @"\+?\d[\d\s\-()]{7,}\d", "[redacted-phone]", RegexOptions.Compiled);
    }
}
