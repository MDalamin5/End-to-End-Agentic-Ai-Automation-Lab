# Glossary

Plain-language terms for this project. No implementation detail here.

**Owner**
The one person who runs the store through the agent. There is a single owner; no other users.

**Owner Console**
The owner's private web window: a chat plus the Store Snapshot. Not a customer-facing shop.

**Storefront (folder)**
The folder that holds the Owner Console's page files. _Avoid_: calling the console "the storefront"; that word normally means a customer shop, which is out of scope.

**Agent**
The AI manager that understands the owner's request, makes a plan, uses tools and replies.

**Tool**
One specific action the agent is allowed to take on the store, such as checking low stock or shipping an order.

**Analyst**
A read-only helper the agent hands report-style work to. It can look at store data but never change it.

**Plan**
The agent's visible checklist for a multi-step request.

**Step**
One tool use by the agent, shown in the chat under "Used N tools".

**Approval Request**
A pause in which the agent asks the owner a yes/no question before a risky change (cancelling an order, or changing a price by more than 20%). _Avoid_: "confirmation gate", "confirm".

**Approve / Decline**
The owner's two answers to an Approval Request. A declined request changes nothing and is reported as "Declined by owner". _Avoid_: saying "cancelled" for a declined request; "cancelled" is only an order status.

**Order status**
Where an order is in its life: pending, shipped, delivered or cancelled.

**Low stock**
A product whose stock is at or below its reorder level.

**Store Snapshot**
The side panel showing current products, orders and customers as cards. It only shows the store; it never changes it. A card's buttons (such as Restock or Ship) just put a request into the chat for the agent to carry out.

**Card action**
A button on a Store Snapshot card. It sends a ready-made request to the chat; the agent does the work, and any Approval Request still applies. _Avoid_: calling it a direct edit.

**Shopper**
A customer browsing the store through the Shopper view. Different from the Owner: a Shopper can look at products and fill a cart but cannot run owner actions such as restocking or cancelling.

**Shopper view**
A second, customer-facing page with its own chat. The Owner Console stays separate and private. _Avoid_: calling it the storefront (that is the folder name).

**Display tool**
A Tool the agent uses to show things rather than to change them. It makes live cards appear in the chat from current store data, so the agent never types product details itself.

**Chat card**
A card drawn inside the chat by a Display tool. Same look as a Store Snapshot card, but it appears in the conversation.

**Cart**
A Shopper's basket of products. Adding to a cart does not take anything off the shelf; only an order does. A cart belongs to one thread.

**Place order**
Turning a cart into a pending order, either by filling in the checkout form or by asking the assistant. Both use the same steps. No payment is taken; the Owner ships it later.

**Checkout**
The form where a Shopper gives a name, email and delivery address to place an order. Orders from the same email belong to the same customer.

**Review**
A star rating and short comment about a product. A product's rating is the average of its reviews.

**Sale price**
A product's current price shown beside a higher "was" price, with a percentage off.

**Product page**
The full-page view of one product (big picture, price, stock, description, Add to cart), opened by clicking a product card in the Shopper view.

**Thread**
One conversation with the agent and its memory. "New chat" starts a fresh thread.

**Audit log**
The diary of every change the agent made or was refused, kept for later review.

**Guided Shopping**
The Shopper view's "talk and choose" mode: the Shop Assistant asks what you need, shows a few picks, learns from your reactions and helps you decide. See specs/11.

**Shop Assistant (Mira)**
The persona the shopper agent plays: a friendly, honest sales person who asks one question at a time and never pushes. _Avoid_: calling it the Agent; the Agent is the owner's manager.

**Quick reply**
A tap-to-answer chip under the Shop Assistant's question. Always includes a way out such as "Just browsing".

**Pick set / Pick card**
At most 3 suggested products, each card with Like, Not for me and Tell me more.

**Shopper notes**
What the Shop Assistant remembers about one shopper in one thread: needs, budget, likes and skips.

**Shortlist**
The shopper's liked products, shown above the cart. Liking is not buying; only the cart and an order are.

**Browse everything**
The header link to the full catalogue (`/browse`), for shoppers who prefer to look on their own. The home page (`/shop`) is the talk with the Shop Assistant.
