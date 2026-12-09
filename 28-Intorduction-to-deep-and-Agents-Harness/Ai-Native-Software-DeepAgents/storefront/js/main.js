// Starts the page: the chat on the left, the Store Snapshot on the right, and the link between them.
import { startChat, ask } from "./chat.js";
import { startSnapshot, onAsk } from "./snapshot.js";

onAsk(ask);       // a card button = a request typed into the chat for the owner
startSnapshot();
startChat();
